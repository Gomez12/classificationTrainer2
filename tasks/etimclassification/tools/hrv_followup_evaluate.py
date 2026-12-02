"""Compare full and heat-recovery-only decisions on matched EPBD views."""

import argparse
from collections import Counter
from functools import partial
from time import monotonic

from deliverables.WebTest.server import Engine
from runtime.epbd import feature_text
from runtime.hrv import (CODES, MEASUREMENTS, combine_role, declared_features, eligible_pair,
                         observations, profile_log_odds, rank_pair)
from runtime.infer import extract_features
from tools.evaluate_runtime import summary
from tools.gpu_capacity import wait_for_gpu
from tools.half_confirmation import audited_feature_metrics
from tools.hrv_profile_fit import observations_without_power
from tools.ordered_breadth_eval import language_pairs, real_product
from tools.prepare_cases import ARTIFACTS
from tools.retrieval_session import checked_rows, checksum, read_json, save_json


def direct_features(engine, row, product, code, source_policy):
    release, locale, evidence = row["version"], row["locale"], row["evidence"]
    policy = engine.policy
    fields = feature_text(product, locale, evidence) if policy.get("epbd_fields") else evidence
    return extract_features(product, release, engine.catalogs[release], engine.model, code, locale, fields,
                            policy["feature_margin"], use_feature_adapter=True,
                            expanded_numeric=policy.get("expanded_numeric", False),
                            feature_evidence=policy.get("feature_evidence"),
                            feature_witness=policy.get("feature_witness"),
                            source_logicals=declared_features(evidence, locale, source_policy))


def exact_by(rows, results, key):
    counts = {}
    for row, result in zip(rows, results, strict=True):
        bucket = counts.setdefault(row[key], {"exact": 0, "cases": 0})
        bucket["cases"] += 1
        bucket["exact"] += row["class_id"] == result["class_id"]
    return counts


def audit_bypass(row, catalog):
    if row["class_id"] not in CODES or "EF022201" not in catalog["Class"][row["class_id"]]["features"]:
        return row
    heading = "By-pass été" if row["locale"] == "fr" else "Zomer by-pass"
    present = None
    for entry in row["evidence"].split(" | ")[3:]:
        key, _, value = entry.partition(": ")
        if key != heading:
            continue
        if value in {"Complete", "Incomplete"}:
            present = True
        elif value == "No by-pass":
            present = False
    if present is None:
        return row
    return {**row, "features_expected": {**row["features_expected"], "EF022201": present}}


def audit_legacy_motor(row, catalog):
    code = "EF022074"
    if row["class_id"] not in CODES or code not in catalog["Class"][row["class_id"]]["features"]:
        return row
    heading = "Type moteur" if row["locale"] == "fr" else "Motortype"
    fields = row["evidence"].split(" | ")
    readings = [{part.removeprefix(f"{heading} {number}: ").upper() for part in fields
                 if part.startswith(f"{heading} {number}: ")} for number in (1, 2)]
    for names, expected in [({"DC", "CC"}, True), ({"AC", "CA"}, False)]:
        if all(values and values <= names for values in readings):
            return {**row, "features_expected": {**row["features_expected"], code: expected}}
    return row


def source_flags(policy):
    return bool(policy.get("bypass_feature")), bool(policy.get("legacy_motor_feature"))


def without_fan_power(row):
    parts = row["evidence"].split(" | ")
    return {**row, "evidence": " | ".join(part for part in parts if not MEASUREMENTS[1].fullmatch(part))}


def reference_outputs(spec, rows, manifest):
    if not (reference := spec.get("reference")):
        return None
    if checksum(reference["path"]) != reference["sha256"]:
        raise ValueError("The cached incumbent output changed")
    if checksum(reference["config"]["path"]) != reference["config"]["sha256"]:
        raise ValueError("The cached incumbent configuration changed")
    old = read_json(reference["path"])
    config = read_json(reference["config"]["path"])
    entry = old["panels"][reference["panel"]]
    if (config["baseline_manifest"] != manifest or entry["rows"] != rows
            or old["config_sha256"] != reference["config"]["sha256"]):
        raise ValueError("The cached incumbent outputs are for a different evaluation")
    return entry["arms"]["incumbent"]["outcomes"]


def panel(engine, spec, policies, production_arm):
    rows = checked_rows(spec)
    if spec.get("heat_recovery_only"):
        rows = [row for row in rows if row["class_id"] in CODES]
    if spec.get("controls_only"):
        rows = [row for row in rows if row["class_id"] not in CODES][:spec["limit"]]
    if families := spec.get("families"):
        rows = [row for row in rows if row["parent_group"] in families]
    if release := spec.get("release"):
        rows = [row for row in rows if row["version"] == release]
    if spec.get("mask_fan_power"):
        rows = [without_fan_power(row) for row in rows if observations(row["evidence"])]
    if not rows:
        raise ValueError("The requested evaluation panel contains no cases")
    rows.sort(key=lambda row: row["version"])
    reference = reference_outputs(spec, rows, engine.pointer["manifest_sha256"])
    outcomes = {name: [] for name in policies}
    outcomes["incumbent"] = []
    scores = []
    runtime_seconds = Counter()
    incumbent_policy = engine.policy.get("epbd_hrv")
    clock = monotonic()
    for index, row in enumerate(rows):
        release, locale, evidence = row["version"], row["locale"], row["evidence"]
        product = real_product(row)
        engine.prepare(release)
        started = monotonic()
        baseline = reference[index] if reference is not None else engine.result(product, release)
        if reference is None:
            runtime_seconds["incumbent"] += monotonic() - started
        outcomes["incumbent"].append(baseline)
        codes = eligible_pair(product, locale, evidence, engine.catalogs[release])
        if bool(codes) == bool(spec.get("controls_only")):
            raise ValueError("The workbook product entered a different inference scope than expected")
        cache = {}
        result_cache = {(baseline["class_id"], source_flags(incumbent_policy or {})): baseline}
        for name, policy in policies.items():
            if not codes:
                outcomes[name].append(baseline)
                continue
            adapter = policy["adapter"]
            prompt = policy.get("prompt", "catalog")
            key = f"{adapter}/{prompt}"
            if key not in cache:
                cache[key] = rank_pair(engine.model, engine.catalogs[release], release, evidence,
                                       locale, codes, adapter, prompt)
            code, margin = cache[key]
            code, margin = combine_role(evidence, code, margin, policy.get("profile"))
            if (weights := policy.get("partial_weights")) and (values := observations_without_power(evidence)):
                score = profile_log_odds(values, weights)
                code, margin = CODES[score >= 0], abs(score)
            if margin < policy["margin"]:
                outcomes[name].append(baseline)
                continue
            decision = (code, source_flags(policy))
            if decision not in result_cache:
                result_cache[decision] = direct_features(engine, row, product, code, policy)
            outcomes[name].append(result_cache[decision])
        if production_arm:
            engine.policy["epbd_hrv"] = policies[production_arm]
            try:
                started = monotonic()
                actual = engine.result(product, release)
                runtime_seconds[production_arm] += monotonic() - started
            finally:
                if incumbent_policy is None:
                    del engine.policy["epbd_hrv"]
                else:
                    engine.policy["epbd_hrv"] = incumbent_policy
            if actual != outcomes[production_arm][-1]:
                raise ValueError("The runtime disagrees with the measured heat-recovery policy")
        scores.append(cache)
    elapsed = monotonic() - clock
    if spec.get("audit_bypass"):
        rows = [audit_bypass(row, engine.catalogs[row["version"]]) for row in rows]
    if spec.get("audit_legacy_motor"):
        rows = [audit_legacy_motor(row, engine.catalogs[row["version"]]) for row in rows]
    arms = {}
    for name, results in outcomes.items():
        stats = summary(rows, results, engine.catalogs)
        stats.pop("offered", None)
        stats["audited_features"] = audited_feature_metrics(rows, results)
        if stats["valid"] != len(rows):
            raise ValueError("Catalog validity failed")
        classes = Counter(row["class_id"] for row, out in zip(rows, results, strict=True)
                          if row["class_id"] == out["class_id"])
        arms[name] = {"runtime": stats, "language_pairs": language_pairs(rows, results),
                      "correct_by_class": classes, "cases_by_class": Counter(row["class_id"] for row in rows),
                      "by_locale": exact_by(rows, results, "locale"), "by_version": exact_by(rows, results, "version"),
                      "outcomes": results}
        print(spec["name"], name, stats["correct"], stats["cases"], dict(classes), flush=True)
    return {"cases": len(rows), "families": len({r["parent_group"] for r in rows}),
            "rows": rows, "arms": arms, "scores": scores,
            "complete_measurements": sum(observations(row["evidence"]) is not None for row in rows if row["class_id"] in CODES),
            "runtime_seconds": runtime_seconds, "seconds": elapsed,
            "paired_cases_per_minute": len(rows) * 60 / elapsed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    config = parser.parse_args().config
    cfg = read_json(config)
    for spec in cfg.get("profiles", []):
        if checksum(spec["path"]) != spec["sha256"]:
            raise ValueError("The fitted numeric profile changed")
        fitted = read_json(spec["path"])["weights"]
        policies = [cfg["policies"][name] for name in spec["arms"]]
        weights = [(policy["partial_weights"] if spec.get("partial") else policy["profile"]["weights"])
                   for policy in policies]
        if any(values != fitted for values in weights):
            raise ValueError("The numeric profile coefficients differ from the fitted artifact")
    engine = Engine("cuda", cfg["candidate"])
    if engine.pointer["manifest_sha256"] != cfg["baseline_manifest"]:
        raise ValueError("The reference bundle changed")
    capacity = partial(wait_for_gpu, cfg["gpu_headroom_mib"], cfg["gpu_wait_seconds"])
    engine.load_model(cuda_capacity=capacity)
    for spec in cfg["adapters"]:
        for path, digest in spec["files"].items():
            if checksum(path) != digest:
                raise ValueError("Trained adapter changed")
        engine.model.load_inference_adapter(spec["path"], spec["name"])
    panels = {}
    for spec in cfg["panels"]:
        panels[spec["name"]] = panel(engine, spec, cfg["policies"], cfg.get("production_arm"))
        save_json(ARTIFACTS / (cfg["id"] + ".json"),
                  {"complete": len(panels) == len(cfg["panels"]), "config_sha256": checksum(config),
                   "production_arm": cfg.get("production_arm"), "panels": panels})


if __name__ == "__main__":
    main()
