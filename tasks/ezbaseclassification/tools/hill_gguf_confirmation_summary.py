"""Summarize reviewed F16 and Q8 Metal runs on independent matched cases."""

import argparse
from collections import Counter, defaultdict
import json
from math import ceil
from pathlib import Path
from statistics import median

from baseline import summarize
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_confidence_fit import rows
from teacher import PROGRESS, TASK

ARMS = ("f16-metal", "q8-metal")


def quantile95(values):
    ordered = sorted(values)
    return ordered[ceil(0.95 * len(ordered)) - 1]


def outcome(row):
    if row["expected"]:
        if row["prediction"] == row["expected"]:
            return "exact"
        return "wrong" if row["prediction"] else "eligible review"
    return "control review" if row["status"] == "needs_review" else "control issue"


def summarize_session(progress):
    results = {arm: [] for arm in ARMS}
    watch = Counter()
    first_rates = defaultdict(list)
    grouped = {}
    blocks = []
    examples = []
    comparisons = Counter()
    shifts = []

    for entry in progress["runs"]:
        if entry["run_status"] != "completed":
            continue
        receipt = entry["provenance"]
        path = ROOT / receipt["path"]
        if digest(path) != receipt["sha256"]:
            raise ValueError(f"The measured run changed: {entry['id']}")
        measured = read_json(path)
        case_rows = rows(measured["panel"])
        for row in case_rows:
            if row["id"] in grouped or row["group"] in watch:
                raise ValueError(f"The session repeated an article or product group: {row['id']}")
            grouped[row["id"]] = row
            watch[row["group"]] += 1
        reports = measured["arms"]
        arm_rows = {arm: rows(reports[arm]["accepted"]) for arm in ARMS}
        if any([r["id"] for r in trace] != [r["id"] for r in case_rows] for trace in arm_rows.values()):
            raise ValueError(f"The measured traces do not match their frozen panel: {entry['id']}")
        config = read_json(TASK / "experiments/configs" / f"{entry['id']}.json")
        rates = {arm: reports[arm]["cases_per_minute"] for arm in ARMS}
        first = config["arm_order"][0]
        first_rates[first].append(rates["q8-metal"] / rates["f16-metal"])
        blocks.append({
            "id": entry["id"], "cases": len(case_rows), "first": first,
            "seconds": entry["elapsed_seconds"], "rates": rates,
            "metrics": {arm: reports[arm]["decision_metrics"] for arm in ARMS},
            "changed_decisions": measured["comparisons"]["f16-metal -> q8-metal"]["changed_decisions"],
            "peak_rss_bytes": {arm: reports[arm]["peak_rss_bytes"] for arm in ARMS},
        })
        for arm, data in arm_rows.items():
            results[arm].extend(data)
        for f16, q8 in zip(*(arm_rows[arm] for arm in ARMS), strict=True):
            key = outcome(f16), outcome(q8)
            comparisons[f"{key[0]} -> {key[1]}"] += 1
            if f16["confidence"] is not None and q8["confidence"] is not None:
                shifts.append(abs(f16["confidence"] - q8["confidence"]))
            if (f16["status"], f16["prediction"]) != (q8["status"], q8["prediction"]):
                source = grouped[f16["id"]]
                examples.append({
                    "id": source["id"], "cohort": source["cohort"], "expected": source["expected"],
                    "group": source["group"], "format": source["format"], "language": source["fixture_language"],
                    "source": source["source"], "evidence": source["evidence"],
                    **{arm: {key: row[key] for key in ("status", "prediction", "reason", "answer", "confidence")}
                       | {"outcome": outcome(row)} for arm, row in zip(ARMS, (f16, q8), strict=True)},
                })
    if not blocks:
        raise ValueError("No completed matched blocks")
    summary = {}
    for arm, trace in results.items():
        case_seconds = [row["case_seconds"] for row in trace]
        forward_seconds = [row["seconds"] for row in trace]
        summary[arm] = {
            "cases_per_minute": 60 * len(trace) / sum(case_seconds),
            "model_only_cases_per_minute": 60 * len(trace) / sum(forward_seconds),
            "scoring_seconds": sum(case_seconds), "forward_seconds": sum(forward_seconds),
            "median_case_seconds": median(case_seconds), "p95_case_seconds": quantile95(case_seconds),
            "peak_rss_bytes": max(block["peak_rss_bytes"][arm] for block in blocks),
            "metrics": summarize(trace),
            **{dimension: {name: summarize([row for row in trace if row[key] == name])
                           for name in sorted({row[key] for row in trace})}
               for dimension, key in (("by_cohort", "cohort"), ("by_format", "format"),
                                      ("by_language", "fixture_language"))},
        }
    return {
        "blocks": blocks, "arms": summary, "pairs": len(grouped),
        "catalog_families": len({row["group"] for row in grouped.values() if row["group"].count("/") == 2}),
        "decision_agreement": len(grouped) - len(examples), "decision_changes": examples,
        "outcome_transitions": dict(comparisons), "q8_rate_over_f16_by_first_arm": dict(first_rates),
        "replayed_cpu_confidence_absolute_shift": (
            {"pairs": len(shifts), "median": median(shifts), "max": max(shifts)} if shifts else None
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--progress", type=Path, default=PROGRESS)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = summarize_session(read_json(args.progress))
    if args.output:
        write_json(args.output, result)
    print(json.dumps({key: result[key] for key in ("blocks", "pairs", "catalog_families", "decision_agreement",
                                                   "outcome_transitions", "q8_rate_over_f16_by_first_arm")}, indent=2))


if __name__ == "__main__":
    main()
