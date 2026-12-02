"""Measure feature candidate coverage when the independently verified class is supplied."""

import argparse
from collections import Counter
from pathlib import Path
from time import monotonic
from unittest.mock import patch

from deliverables.WebTest.server import Engine
from runtime.decisions import feature_prompt
from runtime.infer import extract_features
from tools.evaluate_runtime import result_is_valid
from tools.prepare_cases import ARTIFACTS
from tools.retrieval_session import checked_rows, checksum, read_json, save_json


def measure(engine, rows, expanded, specialist):
    counts, types, gaps = Counter(), {}, []
    with engine.model.use_adapter(specialist), patch("runtime.infer.feature_prompt", wraps=feature_prompt) as trace:
        for row in rows:
            release = row["version"]
            catalog = engine.catalogs[release]
            expected = row["class_id"]
            product = {"product_id": row["id"], "source": row["source"], "ordinal": 1}
            outcome = extract_features(product, release, catalog, engine.model, expected, row["locale"],
                                       row["evidence"][:720], engine.policy["feature_margin"],
                                       expanded_numeric=expanded)
            menus = {call.args[4]: [value for value, _ in call.args[5]] for call in trace.call_args_list}
            trace.reset_mock()
            emitted = {item["feature_id"]: item["value"] for item in outcome["features"]}
            counts.update(cases=1, valid=int(result_is_valid(outcome, catalog)),
                          extra=len(emitted.keys() - row["features_expected"].keys()))
            for code, value in row["features_expected"].items():
                kind = catalog["Feature"][code]["type"]
                provided = value in menus.get(code, ())
                matched = code in emitted and emitted[code] == value
                stats = dict(expected=1, offered=int(provided), matched=int(matched),
                             emitted=int(code in emitted), missing_menu=int(code not in menus))
                counts.update(stats)
                types.setdefault(kind, Counter()).update(stats)
                if not matched:
                    gaps.append({"version": release, "class_id": expected, "feature_id": code,
                                 "kind": kind, "case_id": row["id"], "offered": provided,
                                 "emitted": code in emitted, "value": emitted.get(code)})
    return {"counts": dict(counts), "by_type": types, "gaps": gaps}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = read_json(parser.parse_args().config)
    engine = Engine("cuda", config["baseline_pointer"])
    if engine.pointer["manifest_sha256"] != config["baseline_manifest"]:
        raise ValueError("Reference bundle changed")
    start = monotonic()
    engine.load_model()
    policies = {"released": (False, "feature"), "expanded_numeric": (True, "feature")}
    if challenger := config.get("feature_challenger"):
        for file, expected in config["checkpoint_files"].items():
            if checksum(file) != expected:
                raise ValueError("The feature checkpoint changed")
        engine.model.load_inference_adapter(challenger, "dimension_lora")
        policies = {"released": (False, "feature"), "dimension_lora": (False, "dimension_lora")}
    reports = {}
    for spec in config["panels"]:
        rows = checked_rows(spec)
        ignored = set(spec.get("exclude_features", ()))
        if ignored:
            for row in rows:
                row["features_expected"] = {code: value for code, value in row["features_expected"].items()
                                            if code not in ignored}
        reports[spec["name"]] = {}
        for mode, (expanded, specialist) in policies.items():
            record = measure(engine, rows, expanded, specialist)
            reports[spec["name"]][mode] = record
            print(spec["name"], mode, record["counts"], dict(record["by_type"]), flush=True)
        save_json(ARTIFACTS / f'{config["id"]}.json', {"panels": reports, "seconds": monotonic() - start})


if __name__ == "__main__":
    main()
