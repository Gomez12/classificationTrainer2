"""Freeze fresh ETIM product groups and compare search arms through WebTest."""

import argparse
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from random import Random
from time import monotonic
from unittest.mock import patch

from safetensors import safe_open

from deliverables.WebTest.server import Engine
from runtime.decisions import class_prompt, compact
from runtime.dense import DenseSearch
from tools.embedding_session import coverage, lexical_channels, rank_candidates, retrieve
from tools.evaluate_runtime import summary
from tools.half_confirmation import audited_feature_metrics
from tools.prepare_cases import ARTIFACTS, balanced, supplier_pool, write_rows
from tools.rank_synthesis import authored_rows
from tools.retrieval_session import checked_rows, checksum, read_json, save_json


def freeze(config):
    catalogs = read_json(ARTIFACTS / "catalogs.json")
    known = [row for spec in config["exclude"] for row in checked_rows(spec)]
    occupied = {row["group_id"] for row in known}
    seen_text = {compact(row["evidence"]) for row in known if row.get("evidence")}
    blocked_classes = {row["class_id"] for spec in config["exclude_authored_classes"]
                       for row in checked_rows(spec)}
    authored = list(authored_rows(config["authored"], catalogs))
    if len({row["class_id"] for row in authored}) != len(authored) or any(
        row["class_id"] in blocked_classes for row in authored
    ):
        raise ValueError("An independent authored class is already represented")
    pool, rejected = supplier_pool(catalogs)
    rng = Random(config["seed"])
    rng.shuffle(pool)
    unique = {}
    for row in pool:
        group = row["group_id"]
        if group not in occupied and row["split"] == "confirmation" and compact(row["evidence"]) not in seen_text:
            unique.setdefault(group, row)
    audit = balanced((row for row in unique.values() if row["features"]), config["audit_draw"], 1, config["seed"])
    audit_groups = {row["group_id"] for row in audit}
    provisional = balanced((row for group, row in unique.items() if group not in audit_groups),
                           config["supplier_count"], 1, config["seed"])
    for name, rows in (("authored", authored), ("audit-draw", audit), ("provisional", provisional)):
        file = config["session"] + "-" + name + ".jsonl"
        if (ARTIFACTS / file).exists():
            raise FileExistsError(file)
        write_rows(file, rows)
        print(name, len(rows), len({row["catalog_group"] for row in rows}),
              dict(Counter(row["version"] for row in rows)), checksum(ARTIFACTS / file), flush=True)
    print("Supplier validation skips", rejected, flush=True)


def audited_rows(config):
    candidates = checked_rows(config["audit_draw_panel"])
    catalogs = read_json(ARTIFACTS / "catalogs.json")
    if checksum(config["review"]) != config["review_sha256"]:
        raise ValueError("Supplier audit fingerprint changed")
    selected = []
    for index, item in read_json(config["review"]).items():
        row = candidates[int(index)]
        if row["class_id"] != item["class_id"] or not item["reason"].strip():
            raise ValueError(f"Review does not match supplier row at index {index}")
        expected = {}
        for code, value in item["features"].items():
            if code not in catalogs[row["version"]]["Class"][row["class_id"]]["features"]:
                raise ValueError(f"Reviewed feature {code} does not belong to supplier case at {index}")
            if row["features"].get(code) != value:
                raise ValueError(f"Reviewed feature {code} differs from the typed supplier value at {index}")
            expected[code] = value
        selected.append({**row, "features_expected": expected, "review_reason": item["reason"]})
    write_rows(config["session"] + "-reviewed.jsonl", selected)
    print("Reviewed cases", len(selected), "with typed features",
          sum(bool(row["features_expected"]) for row in selected), flush=True)


class FixedSearch:
    """Supply a frozen wide menu through the same entry point WebTest uses."""

    def __init__(self, menus):
        self.menus = menus

    def lookup(self, release, evidence):
        return self.menus[release, evidence]


def run_outcomes(engine, cases, trace=False):
    engine.search = FixedSearch({(row["version"], row["evidence"]): row["menus"]["wide"] for row in cases})
    results = []
    probe = patch("runtime.infer.class_prompt", wraps=class_prompt) if trace else nullcontext()
    with probe as prompt:
        for row in cases:
            product = {"product_id": row["id"], "source": row["source"], "ordinal": 1,
                       "evidence": {row["locale"]: row["evidence"]}}
            results.append(engine.result(product, row["version"]))
            if prompt is not None:
                row["decision_menu"] = list(prompt.call_args.args[3]) if prompt.called else []
                prompt.reset_mock()
    return results


def loaded_indexes(engine, catalogs):
    vectors = {}
    for release in catalogs:
        with safe_open(engine.index_path(release), framework="pt", device="cpu") as stored:
            if stored.metadata() != engine.index_metadata(release):
                raise ValueError(f"ETIM {release} shipped index does not match rc.3")
            vectors[release] = stored.get_tensor("vectors")
    return vectors


def exact_strata(cases, outcomes, key):
    result = {}
    for row, outcome in zip(cases, outcomes, strict=True):
        counts = result.setdefault(row[key], Counter())
        counts.update(cases=1, exact=row["class_id"] == outcome["class_id"],
                      offered=row["class_id"] in row["menus"]["wide"])
    return dict(sorted(result.items()))


def previous_incumbent(config):
    if "reuse_incumbent" not in config:
        return {}
    reference = config["reuse_incumbent"]
    if checksum(ARTIFACTS / reference["path"]) != reference["sha256"]:
        raise ValueError("Saved incumbent outcomes changed")
    return read_json(ARTIFACTS / reference["path"])["panels"]


def validate_reuse(cases, previous):
    fields = ("id", "version", "locale", "evidence", "group_id", "source", "menus")
    for old, new in zip(previous["rows"], cases, strict=True):
        if any(old[key] != new[key] for key in fields):
            print("Incumbent inputs or search menus differ. Recompute this panel.", flush=True)
            return None
    return previous["outcomes"]


def confirm(config):
    for path, expected in config["checkpoint_files"].items():
        if checksum(path) != expected:
            raise ValueError(f"Checkpoint fingerprint changed: {path}")
    started = monotonic()
    panels = []
    for spec in config["panels"]:
        rows = checked_rows(spec)
        if limit := spec.get("limit"):
            rows = balanced(rows, limit, 1, spec["seed"])
        panels.append((spec, rows))
    for _, rows in panels:
        for row in rows:
            row["evidence"] = row["evidence"][:720]
            row.setdefault("features_expected", {})
    engine = Engine("cuda", config["baseline_pointer"])
    if config.get("baseline_manifest") and engine.pointer["manifest_sha256"] != config["baseline_manifest"]:
        raise ValueError("The incumbent manifest changed after the paired comparison was frozen")
    engine.load_model()
    # Both menus already include the translation channel. Avoid generating it again when judging.
    engine.policy["search"] = "original"
    catalogs = {row["version"]: engine.catalogs[row["version"]] for _, rows in panels for row in rows}
    model = engine.model
    model.load_inference_adapter(config["challenger_dense"], "trained_retrieval")
    indexes = {
        "incumbent": DenseSearch(model, catalogs, adapter="retrieval",
                                 stored_vectors=loaded_indexes(engine, catalogs)),
        "challenger": DenseSearch(model, catalogs, adapter="trained_retrieval"),
    }
    reused = previous_incumbent(config)
    if reused and config.get("trace_final_menu"):
        raise ValueError("The decision-menu trace requires fresh inference for both arms")
    measurements = {}
    destination = ARTIFACTS / f'{config["id"]}.json'
    for spec, rows in panels:
        start = monotonic()
        lexical = lexical_channels(model, catalogs, rows)
        arms = {}
        for name, dense in indexes.items():
            cases = retrieve(rows, lexical, rank_candidates(dense, rows))
            outcomes = None
            if name == "incumbent" and spec["name"] in reused:
                outcomes = validate_reuse(cases, reused[spec["name"]]["arms"][name])
            if outcomes is None:
                outcomes = run_outcomes(engine, cases, config.get("trace_final_menu", False))
            retrieval = coverage(cases)
            metrics = summary([{**row, "measured_menu": row["menus"]["wide"]} for row in cases],
                              outcomes, catalogs)
            if config.get("trace_final_menu"):
                kept = sum(row["class_id"] in row["decision_menu"] for row in cases)
                metrics.update(decision_menu_offered=kept, wide_misses=len(cases) - retrieval["hybrid256"],
                               pruned_before_decision=retrieval["hybrid256"] - kept,
                               wrong_after_offered=kept - metrics["correct"])
            if spec.get("features"):
                metrics["audited_features"] = audited_feature_metrics(cases, outcomes)
            arms[name] = {"retrieval": retrieval, "runtime": metrics,
                          "by_locale": exact_strata(cases, outcomes, "locale"),
                          "by_version": exact_strata(cases, outcomes, "version"),
                          "rows": cases, "outcomes": outcomes}
            print(spec["name"], name, retrieval, metrics, flush=True)
        seconds = monotonic() - start
        measurements[spec["name"]] = {
            "arms": arms, "cases": len(rows), "groups": len({row["group_id"] for row in rows}),
            "families": len({row["catalog_group"] for row in rows}), "seconds": seconds,
            "paired_cases_per_minute": len(rows) * 60 / seconds,
        }
        save_json(destination, {"panels": measurements, "complete": len(measurements) == len(panels),
                                "seconds": monotonic() - started})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = read_json(parser.parse_args().config)
    {"freeze": freeze, "audit": audited_rows, "confirm": confirm}[config["mode"]](config)


if __name__ == "__main__":
    main()
