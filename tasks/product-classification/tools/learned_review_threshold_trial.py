"""Measure deterministic selective use of archived fitted classification decisions."""

import argparse
from collections import Counter, defaultdict
from itertools import product
from math import isfinite
from pathlib import Path

from framework.datasets.registry import read_jsonl
from framework.experiments.runner import now
from framework.methodology.state import ROOT, digest, read_json, write_json
from long_trial import TASK, page


def classify(row, decision):
    expected = row["expected"]
    if expected:
        return "exact" if decision == expected else "wrong" if decision else "review"
    if row.get("validation_status") == "unresolved":
        return "unresolved_issued" if decision else "unresolved_review"
    return "incorrect_issue" if decision else "appropriate_review"


def shortlist(path, candidates):
    return (candidates.index(path) + 1) if path in candidates else float("inf")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    spec = read_json(args.spec)
    folder, number = args.spec.parent, spec["round"]
    progress = read_json(folder / "progress.json")
    controls = spec["threshold_replay"]
    prior = progress["rounds"][controls["paired_run"] - 1]
    if prior["status"] != "measured" or not prior.get("teacher_review"):
        raise ValueError("Expected reviewed, complete model predictions")
    receipt = prior["diagnostics"]
    path = ROOT / receipt["path"]
    config = read_json(TASK / "experiments/configs" / f"{spec['session']}-{prior['round']:02}.json")
    if digest(path) != receipt["sha256"] or receipt["sha256"] != controls["diagnostics_sha256"]:
        raise ValueError("Candidate predictions differ from the recorded paired run")
    policies = [(float(margin), int(rank)) for margin, rank in product(controls["margins"], controls["ranks"])]
    if not all(isfinite(margin) and margin >= 0 and 1 <= rank <= 8 for margin, rank in policies):
        raise ValueError("Unexpected development thresholds")
    grouped = defaultdict(dict)
    for row in read_jsonl(path):
        key = row["suite"], row["id"]
        arm = row["method"]
        if arm in grouped[key]:
            raise ValueError("A replay article has a repeated method")
        grouped[key][arm] = row
    if len(grouped) != sum(panel["count"] for panel in config["panels"].values()):
        raise ValueError("The archived evaluation is incomplete")
    totals = defaultdict(lambda: defaultdict(Counter))
    added = defaultdict(lambda: defaultdict(Counter))
    decisions = []
    for (panel, locator), arms in grouped.items():
        ref, fit = arms["reference"], arms["challenger"]
        check = ("expected", "group", "candidates", "validation_status")
        if any(ref[key] != fit[key] for key in check):
            raise ValueError("The two arms differ in article evidence or retrieval")
        scope = "native" if "native_review" in config["panels"][panel] else "synthetic"
        expected = ref["expected"]
        old, new = ref["prediction"], fit["prediction"]
        margin = fit["margin"]
        rank = shortlist(new, fit["candidates"])
        totals[scope]["reference"][classify(ref, old)] += 1
        totals[scope]["adapted"][classify(ref, new)] += 1
        if old is None and new:
            decisions.append({"panel": panel, "locator": locator, "expected": expected, "new": new,
                              "margin": margin, "rank": rank if isfinite(rank) else None,
                              "purpose": classify(ref, new)})
        for cut, maximum_rank in policies:
            key = f"margin={cut:g},rank={maximum_rank}"
            promote = old is None and new and isinstance(margin, (int, float)) and margin >= cut and rank <= maximum_rank
            totals[scope][key][classify(ref, new if promote else old)] += 1
            if promote:
                added[scope][key][classify(ref, new)] += 1
    result = {"round": number, "hypothesis": spec["hypothesis"], "status": "measured", "metrics": {},
              "updated_at": now(), "device": "cpu", "phase": "Saved selective development decisions",
              "release_eligible": False, "decision_thresholds": {"reference": receipt["sha256"],
                  "matched_cases": len(grouped), "totals": totals, "added_choices": added}}
    write_json(folder / f"result-{number:02}.json", result)
    write_json(folder / f"threshold-examples-{number:02}.json", decisions)
    page(TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html", progress, result)


if __name__ == "__main__":
    main()
