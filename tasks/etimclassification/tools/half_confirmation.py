"""Compare frozen ETIM policies through the ordinary inference path."""

import argparse
from contextlib import nullcontext
import json
from time import monotonic

from tools.evaluate_runtime import summary
from tools.prepare_cases import ARTIFACTS
from tools.retrieval_session import (build_menus, checked_rows, checksum, judge_menus, model_inputs,
                                     read_json, save_json, stats)
from runtime.infer import infer_row


def audited_feature_metrics(rows, results):
    counts = {"expected": 0, "emitted": 0, "matched": 0,
              "expected_given_correct_class": 0, "emitted_given_correct_class": 0}
    for row, outcome in zip(rows, results, strict=True):
        expected = row["features_expected"]
        emitted = {feature["feature_id"]: feature["value"] for feature in outcome["features"]
                   if feature["feature_id"] in expected}
        counts["expected"] += len(expected)
        counts["emitted"] += len(emitted)
        if outcome["class_id"] == row["class_id"]:
            counts["matched"] += sum(value == expected[code] for code, value in emitted.items())
            counts["expected_given_correct_class"] += len(expected)
            counts["emitted_given_correct_class"] += len(emitted)
    for name, denominator in (("precision", "emitted"), ("recall", "expected"),
                              ("precision_given_correct_class", "emitted_given_correct_class"),
                              ("recall_given_correct_class", "expected_given_correct_class")):
        counts[name] = counts["matched"] / counts[denominator] if counts[denominator] else None
    return counts


def run_panel(model, catalogs, config, spec, frozen_rows, menus):
    started = monotonic()
    observations = {}
    for name, arm in config["policies"].items():
        arm_started = monotonic()
        adapter = model.use_adapter(arm["adapter"]) if arm.get("adapter") else nullcontext()
        with adapter:
            results = []
            for row, candidates in zip(frozen_rows, menus, strict=True):
                menu = candidates[arm["menu"]]
                product = {"product_id": row["id"], "source": row["source"], "ordinal": 1,
                           "evidence": {row["locale"]: row["evidence"]}}
                if spec.get("features"):
                    outcome = infer_row(product, row["version"], catalogs, None, model,
                                        config["class_margin"], config["feature_margin"],
                                        class_rank_prior=arm.get("rank_prior", 0),
                                        class_unknown_bias=arm.get("unknown_bias", 0), use_feature_adapter=True,
                                        catalog_options=menu)
                    results.append(outcome)
                row.setdefault("menus", {})[name] = menu
            if spec.get("features"):
                for row, outcome in zip(frozen_rows, results, strict=True):
                    row.setdefault("predictions", {})[name] = outcome["class_id"]
                measured = [{**row, "measured_menu": row["menus"][name]} for row in frozen_rows]
                observations[name] = {"class": stats(frozen_rows, name),
                                      "runtime": summary(measured, results, catalogs),
                                      "audited_features": audited_feature_metrics(frozen_rows, results),
                                      "results": results}
            else:
                judge_menus(catalogs, model, frozen_rows, name, arm.get("rank_prior", 0),
                            config["class_margin"], arm.get("unknown_bias", 0))
                observations[name] = {"class": stats(frozen_rows, name)}
        observations[name]["inference_seconds"] = monotonic() - arm_started
    seconds = monotonic() - started
    panel = {"cases": len(frozen_rows), "seconds": seconds,
             "paired_cases_per_minute": len(frozen_rows) * 60 / seconds,
             "arms": observations, "rows": frozen_rows}
    print(spec["name"], json.dumps({name: {k: v for k, v in obs.items() if k != "results"}
                                   for name, obs in observations.items()}), flush=True)
    return panel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    config = read_json(parser.parse_args().config)
    catalogs = read_json(ARTIFACTS / "catalogs.json")
    for path, expected in config.get("checkpoints", {}).items():
        if checksum(path) != expected:
            raise ValueError(f"Checkpoint changed after policy selection: {path}")
    model = model_inputs(config)
    if config.get("feature_adapter"):
        model.load_feature_adapter(config["feature_adapter"])
    if config.get("challenger_adapter"):
        model.load_inference_adapter(config["challenger_adapter"], "challenger")
    destination = ARTIFACTS / f'{config["id"]}.json'
    inputs = [(spec, checked_rows(spec)) for spec in config["panels"]]
    all_rows = [row for _, rows in inputs for row in rows]
    for row in all_rows:
        row["evidence"] = row["evidence"][:720]
    menu_names = list(dict.fromkeys(arm["menu"] for arm in config["policies"].values()))
    started = monotonic()
    all_menus = build_menus(config, catalogs, model, all_rows, menu_names)
    search_seconds = monotonic() - started
    panels = {}
    offset = 0
    for spec, rows in inputs:
        menus = all_menus[offset:offset + len(rows)]
        panels[spec["name"]] = run_panel(model, catalogs, config, spec, rows, menus)
        offset += len(rows)
        save_json(destination, {"panels": panels, "search_seconds": search_seconds,
                                "complete": len(panels) == len(inputs)})


if __name__ == "__main__":
    main()
