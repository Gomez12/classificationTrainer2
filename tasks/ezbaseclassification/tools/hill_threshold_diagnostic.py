"""Compare an incumbent decision threshold with a fitted checkpoint using frozen scores."""

import argparse
import json
from pathlib import Path
from time import monotonic

from baseline import summarize
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_evaluate import paired_measures
from hill_model import assert_inputs, prediction
from teacher import FOLDER, update_current


def rescore(row, threshold):
    if not row["menu"]:
        return row
    choice, _, _ = prediction(row["scores"], row["menu"], threshold)
    return {**row, "prediction": choice}


def read_pairs(document):
    with (ROOT / document["trace"]).open(encoding="utf-8") as handle:
        pairs = list(map(json.loads, handle))
    if len(pairs) != document["records"]:
        raise ValueError("The threshold audit expected the complete matched cohort")
    for row in pairs:
        base, fitted = row["base"], row["fitted"]
        if any(base[field] != fitted[field] for field in ("id", "group", "expected", "menu")):
            raise ValueError("Compared scores used different records or candidates")
        for arm in (base, fitted):
            if rescore(arm, 1.0)["prediction"] != arm["prediction"]:
                raise ValueError("Cached decisions do not reproduce the original cutoff")
    return pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    started = monotonic()
    panels = config["panels"]
    development = read_pairs(panels["development"])
    target = summarize(row["fitted"] for row in development).get("wrong", 0)
    curve = {margin: summarize(rescore(row["base"], margin) for row in development)
             for margin in config["thresholds"]}
    admissible = [margin for margin, metrics in curve.items() if metrics.get("wrong", 0) <= target]
    if not admissible:
        raise ValueError("The registered cutoffs do not reach the development error target")
    cutoff = max(admissible, key=lambda value: (curve[value].get("correct", 0), -value))
    scores = {}
    diagnostics = {}
    for name, document in panels.items():
        rows = development if name == "development" else read_pairs(document)
        incumbent = [row["base"] for row in rows]
        revised = [rescore(row, cutoff) for row in incumbent]
        fitted = [row["fitted"] for row in rows]
        scores[document["label"]] = {"incumbent": summarize(incumbent),
                                     "incumbent_adjusted": summarize(revised), "expanded": summarize(fitted)}
        diagnostics[name] = paired_measures(zip(incumbent, revised))
    metrics = {"selected_incumbent_threshold": cutoff, "development_wrong_issue_target": target,
               "rescored_records": sum(doc["records"] for doc in panels.values()), "new_forwards": 0}
    report = {"selection_curve": curve, "scores": scores, "paired_changes": diagnostics,
              "metrics": metrics, "seconds": monotonic() - started}
    path = FOLDER / f"{config['id']}.json"
    write_json(path, report)
    update_current(phase="Completed the frozen-score threshold diagnostic", scores=scores, hill_metrics=metrics,
                   diagnostics={"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)}, device="cpu")


if __name__ == "__main__":
    main()
