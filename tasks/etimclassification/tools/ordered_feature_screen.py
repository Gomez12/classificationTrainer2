"""Measure feature changes with the known class and a fixed classification policy."""

import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
from functools import partial
from time import monotonic

from deliverables.WebTest.server import Engine
from runtime.infer import extract_features
from tools.evaluate_runtime import result_is_valid, summary
from tools.gpu_capacity import wait_for_gpu
from tools.half_confirmation import audited_feature_metrics
from tools.ordered_evaluate import product
from tools.prepare_cases import ARTIFACTS
from tools.retrieval_session import checksum, read_json, save_json


def extracted(engine, row, policy, class_id):
    menu, scores = {}, {}
    result = extract_features(product(row), row["version"], engine.catalogs[row["version"]], engine.model,
                              class_id, row["locale"], row["evidence"][:720],
                              policy.get("margin", engine.policy["feature_margin"]),
                              use_feature_adapter=not policy.get("adapter"), expanded_numeric=False,
                              feature_evidence=policy.get("evidence"), evidence_trace=menu, feature_scores=scores,
                              feature_witness=policy.get("witness"))
    return result, menu, scores


def filtered(result, scores, margin):
    weak = {code for code, confidence in scores.items() if confidence < margin}
    if not weak:
        return result
    features = [feature for feature in result["features"] if feature["feature_id"] not in weak]
    unresolved = [*result["unresolved_features"],
                  *({"feature_id": code, "reason": "uncertain_value"} for code in sorted(weak))]
    return {**result, "features": features, "unresolved_features": unresolved}


def measurements(catalogs, rows, outputs, menus):
    types = {}
    details = []
    for row, result, menu in zip(rows, outputs, menus, strict=True):
        catalog = catalogs[row["version"]]
        emitted = {item["feature_id"]: item["value"] for item in result["features"]}
        if not result_is_valid(result, catalog):
            raise ValueError("An extraction result is invalid for its catalog class")
        correct_class = row["class_id"] == result["class_id"]
        for code, expected in row["features_expected"].items():
            kind = catalog["Feature"][code]["type"]
            matched = correct_class and code in emitted and emitted[code] == expected
            counts = {
                "expected": 1, "offered": int(correct_class and expected in menu.get(code, ())),
                "emitted": int(code in emitted), "matched": int(matched),
                "wrong_value": int(code in emitted and not matched),
            }
            types.setdefault(kind, Counter()).update(counts)
            details.append({"case_id": row["id"], "feature_id": code, "expected": expected,
                            "emitted": emitted.get(code), "offered": counts["offered"], "matched": matched})
        extras = emitted.keys() - row["features_expected"].keys()
        for code in extras:
            key = "unsupported_emissions" if code in row.get("unsupported", ()) else "unreviewed_emissions"
            types.setdefault(catalog["Feature"][code]["type"], Counter()).update({key: 1})
    return types, details


def summarize_arm(catalogs, rows, results, menus, shared):
    measured = [{**row, "measured_menu": row["menus"]["wide"]} for row in rows]
    result = summary(measured, shared, catalogs)
    audited = audited_feature_metrics(rows, shared)
    result["audited_features"] = audited
    types, details = measurements(catalogs, rows, results, menus)
    oracle = audited_feature_metrics(rows, results)
    controls = [(row, actual, given) for row, actual, given in zip(rows, shared, results, strict=True)
                if row.get("unsupported")]
    if controls:
        checked = sum(len(row["unsupported"]) for row, _, _ in controls)
        for metrics, index in ((oracle, 2), (audited, 1)):
            metrics["unsupported_checked"] = checked
            metrics["unsupported_emissions"] = sum(
                item["feature_id"] in control[0]["unsupported"]
                for control in controls for item in control[index]["features"])
    versions = defaultdict(list)
    for row, actual, known in zip(rows, shared, results, strict=True):
        versions[row["version"]].append((row, actual, known))
    by_release = {}
    for release, entries in versions.items():
        selected, actual, known = zip(*entries, strict=True)
        by_release[release] = {"runtime": audited_feature_metrics(selected, actual),
                               "known_class": audited_feature_metrics(selected, known)}
    return {"runtime": result, "known_class": oracle, "known_class_by_type": types,
            "feature_by_release": by_release, "known_class_details": details, "outcomes": shared}


def feature_delta(rows, before, after):
    counts = Counter(gained=0, lost=0)
    for row, previous, current in zip(rows, before, after, strict=True):
        old = ({item["feature_id"]: item["value"] for item in previous["features"]}
               if previous["class_id"] == row["class_id"] else {})
        new = ({item["feature_id"]: item["value"] for item in current["features"]}
               if current["class_id"] == row["class_id"] else {})
        for code, expected in row["features_expected"].items():
            prior, now = old.get(code) == expected, new.get(code) == expected
            counts.update(gained=now and not prior, lost=prior and not now)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    cfg = read_json(parser.parse_args().config)
    engine = Engine("cuda", cfg["candidate"])
    if engine.pointer["manifest_sha256"] != cfg["baseline_manifest"]:
        raise ValueError("Feature adapter reference changed")
    source = ARTIFACTS / cfg["class_confirmation"]["path"]
    if checksum(source) != cfg["class_confirmation"]["sha256"]:
        raise ValueError("The fixed class outcomes changed")
    class_data = read_json(source)
    if not class_data["complete"]:
        raise ValueError("A complete class test is required")
    memory = cfg.get("gpu_headroom_mib")
    capacity = partial(wait_for_gpu, memory, cfg["gpu_wait_seconds"]) if memory else None
    engine.load_model(cuda_capacity=capacity)
    for policy in cfg["policies"].values():
        for adapter in (policy[key] for key in ("adapter", "witness") if key in policy):
            for path, expected in adapter["files"].items():
                if checksum(path) != expected:
                    raise ValueError("Feature adapter files changed")
            engine.model.load_inference_adapter(adapter["path"], adapter["name"])
    panels = {}
    start = monotonic()
    for name in cfg["panels"]:
        before_panel = monotonic()
        panel = class_data["panels"][name]
        rows = panel["rows"]
        reference = panel["arms"][cfg["class_confirmation"]["arm"]]["outcomes"]
        arms = {}
        for arm, policy in cfg["policies"].items():
            adapter = policy.get("adapter")
            active = engine.model.use_adapter(adapter["name"]) if adapter else nullcontext()
            with active:
                pairs = [extracted(engine, row, policy, row["class_id"]) for row in rows]
                shared_pairs = []
                for row, previous, known in zip(rows, reference, pairs, strict=True):
                    if previous["class_id"] == row["class_id"]:
                        shared_pairs.append(known)
                    elif previous["class_id"] and cfg.get("all_classified"):
                        shared_pairs.append(extracted(engine, row, policy, previous["class_id"]))
                    else:
                        shared_pairs.append((previous, {}, {}))
            lowest_margin = policy.get("margin", engine.policy["feature_margin"])
            for variant, margin in ((arm, lowest_margin), *(
                    (f"{arm}_{value:g}", value) for value in policy.get("higher_margins", ()))):
                if margin < lowest_margin:
                    raise ValueError("A post-inference margin must be at least the original margin")
                results = [filtered(result, scores, margin) for result, _, scores in pairs]
                shared = [filtered(result, scores, margin) for result, _, scores in shared_pairs]
                measurement = summarize_arm(engine.catalogs, rows, results, [menu for _, menu, _ in pairs], shared)
                arms[variant] = measurement
                print(name, variant, measurement["known_class"], measurement["known_class_by_type"], flush=True)
        elapsed = monotonic() - before_panel
        if "incumbent" in arms:
            for values in arms.values():
                values["paired_end_to_end"] = feature_delta(rows, arms["incumbent"]["outcomes"], values["outcomes"])
        panels[name] = {"cases": len(rows), "families": panel["families"], "arms": arms,
                        "paired_cases_per_minute": len(rows)*60/elapsed, "seconds": elapsed}
        save_json(ARTIFACTS / (cfg["id"] + ".json"), {"panels": panels, "complete": len(panels)==len(cfg["panels"]),
                                                    "seconds": monotonic()-start})


if __name__ == "__main__":
    main()
