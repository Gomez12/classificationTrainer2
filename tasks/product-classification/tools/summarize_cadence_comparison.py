"""Summarize fresh timing windows on the already recorded package comparison."""

import argparse
from datetime import datetime
from pathlib import Path

from framework.datasets.registry import read_jsonl
from framework.methodology.state import ROOT, digest, identifier, read_json, write_json


TASK = Path(__file__).resolve().parents[1]
FIELDS = ("expected", "group", "validation_status", "prediction", "status", "candidates")


def trace(run):
    descriptor = run["diagnostics"]
    source = (ROOT / descriptor["path"]).resolve()
    if not source.is_relative_to(ROOT / ".artifacts") or digest(source) != descriptor["sha256"]:
        raise ValueError("A private timing trace differs from its recorded hash")
    entries = {}
    for row in read_jsonl(source):
        key = row["suite"], row["id"], row["method"]
        if row["recorded_reference"] or key in entries:
            raise ValueError("Timing comparisons require distinct fresh outcomes")
        entries[key] = tuple(row[field] for field in FIELDS)
    pairs = {(panel, key) for panel, key, _ in entries}
    if len(entries) != 2 * len(pairs):
        raise ValueError("The trace contains an unfinished article comparison")
    return entries


def elapsed(start, end):
    return round((datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds(), 3)


def summary(session, numbers):
    directory = TASK / "experiments/evaluations"
    initial = read_json(directory / f"{session}-cadence.json")
    earlier = read_json(directory / f"{identifier(initial['comparison_session'])}.json")
    original = next(run for run in earlier["rounds"] if run["round"] == initial["comparison_round"])
    benchmark = trace(original)
    data = read_json(directory / f"{session}.json")
    index = {row["round"]: row for row in data["rounds"]}
    observed = {}
    windows = []
    for number in numbers:
        row = index[number]
        if (row["status"] not in {"measured", "partial"} or not row["teacher_review"]
                or row["standalone_bundle"] != original["standalone_bundle"]
                or row["challenger_bundle"] != original["challenger_bundle"]):
            raise ValueError("Every window requires the original package pair and a completed review")
        piece = trace(row)
        if piece.keys() & observed.keys() or not piece.keys() <= benchmark.keys():
            raise ValueError("A timed window duplicates or replaces an article or arm")
        observed.update(piece)
        windows.append({"run": number, "paired_articles": len(piece) // 2, "worker_seconds": row["runtime_seconds"],
                        "first_worker_to_result_seconds": elapsed(index[numbers[0]]["started_at"], row["finished_at"]),
                        "diagnostics": row["diagnostics"]})
    if list(observed) != list(benchmark)[:len(observed)]:
        raise ValueError("The comparison must preserve the exact article and arm order")
    differences = [{"panel": k[0], "id": k[1], "arm": k[2],
                    "fields": [field for field, a, b in zip(FIELDS, value, benchmark[k], strict=True) if a != b]}
                   for k, value in observed.items() if value != benchmark[k]]
    return {"session": session, "comparison_session": initial["comparison_session"],
            "comparison_round": original["round"], "comparison_diagnostics": original["diagnostics"],
            "complete": observed.keys() == benchmark.keys(), "paired_articles": len(observed) // 2,
            "target_articles": len(benchmark) // 2,
            "prior_worker_seconds": original["runtime_seconds"],
            "repeated_worker_seconds": round(sum(row["worker_seconds"] for row in windows), 3),
            "prior_worker_to_review_seconds": elapsed(original["started_at"], original["teacher_review"]["reviewed_at"]),
            "repeated_worker_to_review_seconds": elapsed(index[numbers[0]]["started_at"],
                                                         index[numbers[-1]]["teacher_review"]["reviewed_at"]),
            "windows": windows, "differences": differences}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=identifier)
    parser.add_argument("round", type=int, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write_json(args.output, summary(args.session, args.round))


if __name__ == "__main__":
    main()
