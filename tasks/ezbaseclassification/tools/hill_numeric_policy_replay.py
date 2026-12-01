"""Measure fixed review and retrieval-prior policies on numeric development logits."""

import argparse
from collections import Counter, defaultdict
from math import sqrt
from pathlib import Path
from time import monotonic

from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_confidence_fit import rows
from hill_model import assert_inputs
from hill_numeric_margin_audit import classify_numeric
from teacher import FOLDER, update_current


def transform(arms, weight, rank_prior):
    original = arms["original"]["scores"]
    fitted = arms["candidate"]["scores"]
    if len(original) != len(fitted):
        raise ValueError("The replay models must score identical numeric options")
    values = [before + weight * (after - before) for before, after in zip(original, fitted, strict=True)]
    if rank_prior:
        for rank in range(1, len(values)):
            values[rank] += rank_prior / sqrt(rank)
    return values


def reference_outcome(row, transformed, policy):
    paths = row["paths"]
    predicted = classify_numeric(paths, transformed, policy["sibling_margin"], policy["review_margin"])
    ordered = sorted(range(1, len(transformed)), key=transformed.__getitem__, reverse=True)
    return predicted, [paths[index - 1] for index in ordered[:10]]


def measure(records, rules):
    reports = []
    for policy in rules:
        stats = defaultdict(Counter)
        for row in records:
            choices = transform(row["arms"], policy["fit_weight"], policy["retrieval_prior"])
            prediction, ranked = reference_outcome(row, choices, policy)
            expected = row["expected"]
            for name in ("all", row["cohort"]):
                stats[name].update({"eligible": int(bool(expected)), "exact": int(bool(expected and prediction == expected)),
                                    "wrong": int(bool(expected and prediction and prediction != expected)),
                                    "controls": int(not expected), "reviewed": int(not expected and not prediction),
                                    "top_one": int(bool(expected and expected in ranked[:1])),
                                    "top_ten": int(bool(expected and expected in ranked))})
        reports.append({"policy": policy, "metrics": stats})
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    started = monotonic()
    records = [row for descriptor in config["traces"] for row in rows(descriptor)]
    if len(records) != len({row["id"] for row in records}) or any(not row["cohort"].endswith(("development", "exploration"))
                                                                  for row in records):
        raise ValueError("Calibration requires distinct development-only observations")
    reports = measure(records, config["rules"])
    seconds = monotonic() - started
    path = FOLDER / f"{config['id']}.json"
    write_json(path, {"pairs": len(records), "families": len({row["group"] for row in records}), "seconds": seconds,
                      "reports": reports})
    update_current(phase=f"Replayed {len(reports)} fixed numeric policies on {len(records)} development groups",
                   device="cpu", hill_metrics={"paired cases": len(records), "pairs per minute": 60 * len(records) / seconds},
                   provenance={"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)})


if __name__ == "__main__":
    main()
