"""Compare feature specialists on already-selected ETIM classes."""

import argparse
from collections import Counter
from time import monotonic

from runtime.infer import extract_features
from tools.evaluate_runtime import result_is_valid
from tools.half_confirmation import audited_feature_metrics
from tools.prepare_cases import ARTIFACTS
from tools.retrieval_session import checked_rows, checksum, model_inputs, read_json, save_json


def measure(model, catalogs, rows, thresholds, challenger, expanded=False):
    name = "feature_challenger" if challenger else "feature"
    predictions, margins = [], []
    with model.use_adapter(name):
        for row in rows:
            release = row["version"]
            source = {"product_id": row["id"], "source": row["source"], "ordinal": 1}
            scores = {}
            predictions.append(extract_features(source, release, catalogs[release], model, row["class_id"],
                                                row["locale"], row["evidence"], min(thresholds),
                                                feature_scores=scores, expanded_numeric=expanded))
            margins.append(scores)
    experiments = {}
    for threshold in thresholds:
        outcomes = [{**out, "features": [feature for feature in out["features"]
                                       if scores[feature["feature_id"]] >= threshold]}
                    for out, scores in zip(predictions, margins, strict=True)]
        counts = audited_feature_metrics(rows, outcomes)
        counts["valid"] = sum(result_is_valid(out, catalogs[row["version"]])
                              for row, out in zip(rows, outcomes, strict=True))
        counts["extra_values"] = sum(feature["feature_id"] not in row["features_expected"]
                                     for row, out in zip(rows, outcomes, strict=True)
                                     for feature in out["features"])
        counts["by_feature"] = dict(Counter(feature["feature_id"] for out in outcomes for feature in out["features"]))
        experiments[str(threshold)] = {"metrics": counts, "outcomes": outcomes}
    return experiments


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    cfg = read_json(parser.parse_args().config)
    for path, expected in cfg["checkpoints"].items():
        if checksum(path) != expected:
            raise ValueError(f"Checkpoint changed: {path}")
    catalogs = read_json(ARTIFACTS / "catalogs.json")
    model = model_inputs(cfg)
    model.load_feature_adapter(cfg["feature_adapter"])
    model.load_inference_adapter(cfg["feature_challenger"], "feature_challenger")
    results = {}
    start = monotonic()
    for spec in cfg["panels"]:
        rows = checked_rows(spec)
        data = {}
        modes = {"current": (False, False), "challenger": (True, False)}
        if cfg.get("compare_expanded"):
            modes.update(current_expanded=(False, True), challenger_expanded=(True, True))
        for name, (challenger, expanded) in modes.items():
            data[name] = measure(model, catalogs, rows, cfg["thresholds"], challenger, expanded)
            for threshold, item in data[name].items():
                m = item["metrics"]
                print(spec["name"], name, threshold, m["matched"], "/", m["expected"],
                      "output on reviewed codes", m["emitted"], "extra", m["extra_values"], flush=True)
        results[spec["name"]] = {**data, "rows": rows}
    save_json(ARTIFACTS / f'{cfg["id"]}.json', {"seconds": monotonic() - start, "panels": results})


if __name__ == "__main__":
    main()
