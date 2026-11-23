"""Retain the unadapted category decisions and isolate learned rejection of unsupported choices."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from framework.experiments.runner import now
from framework.methodology.state import ROOT, digest, read_json, write_json
from long_trial import TASK, page
from position_balanced_benchmark_trial import archive_rows
from source_route_replay_trial import count_outcome


def veto(ref, comparison, cutoff):
    gap = comparison.get("review_margin")
    if ref["status"] == "classified" and comparison.get("attempted") and gap is not None and gap >= cutoff:
        return {**ref, "status": "needs_review", "prediction": None}
    return ref


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True, type=Path)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--deadline", required=True, type=float)
    args = parser.parse_args()
    spec = read_json(args.spec)
    folder, number = args.spec.parent, spec["round"]
    session = read_json(folder / "progress.json")
    controls = spec["review_veto"]
    cutoff = controls["threshold"]
    if cutoff != 1.0:
        raise ValueError("The prior independently measured rejection margin must be retained")
    before_path = (TASK / controls["broad_receipt"]["path"]).resolve()
    if (not before_path.is_relative_to(TASK / "experiments/evaluations")
            or digest(before_path) != controls["broad_receipt"]["sha256"]):
        raise ValueError("The learned benchmark proof changed")
    receipt = read_json(before_path)
    if receipt["challenger"] != controls["package"]:
        raise ValueError("The registered learned package differs")
    scope = defaultdict(lambda: defaultdict(Counter))
    changes = defaultdict(Counter)
    groups = defaultdict(set)
    seen = set()
    for index, trace in receipt["source_traces"].items():
        run = session["rounds"][int(index) - 1]
        if run["diagnostics"] != trace or not run.get("teacher_review") or run["candidate"] != controls["package"]:
            raise ValueError("The benchmark is missing a reviewed package trace")
        for row in archive_rows(trace, folder):
            key = row["suite"], row["id"]
            if key in seen:
                continue
            seen.add(key)
            reference, fitted = row["reference"], row["learned"]
            selected = veto(reference, row["comparison"], cutoff)
            for name, result in (("reference", reference), ("fitted", fitted), ("veto", selected)):
                count_outcome(scope["benchmark_native"][name], {**row, **result})
            groups["benchmark_native"].add(row["group"])
            changes["benchmark_native"]["veto_comparisons_needed"] += (
                reference["status"] == "classified" and row["comparison"].get("attempted", False))
            if reference is not selected:
                changes["benchmark_native"]["withdrawn"] += 1
                changes["benchmark_native"]["exact_lost"] += bool(row["expected"] and row["expected"] == reference["prediction"])
    if len(seen) != receipt["totals"]["reference"]["records"]:
        raise ValueError("The retrospective package benchmark is incomplete")
    for name, receipt_arm in (("reference", "reference"), ("fitted", "challenger")):
        current, expected = scope["benchmark_native"][name], receipt["totals"][receipt_arm]
        if any(current[a] != expected[b] for a, b in (("cases", "records"), ("eligible", "eligible"),
                                                        ("correct", "correct"), ("wrong", "wrong"))):
            raise ValueError("The recorded standard release outcomes did not reproduce the benchmark")
    earlier = session["rounds"][controls["runtime_round"] - 1]
    if earlier["diagnostics"]["sha256"] != controls["runtime_trace_sha256"] or not earlier.get("teacher_review"):
        raise ValueError("The reviewed prototype trace changed")
    for row in archive_rows(earlier["diagnostics"], folder):
        cohort = "prior_golden_synthetic" if row["validation_status"] is None else "prior_native"
        reference, fitted = (row["arms"][name] for name in ("reference", "learned"))
        selected = veto(reference, fitted["comparison"], cutoff)
        for name, result in (("reference", reference), ("fitted", fitted), ("veto", selected)):
            count_outcome(scope[cohort][name], {**row, **result, "candidates": ()})
        groups[cohort].add(row["group"])
        changes[cohort]["veto_comparisons_needed"] += (
            reference["status"] == "classified" and fitted["comparison"].get("attempted", False))
        if reference is not selected:
            changes[cohort]["withdrawn"] += 1
            changes[cohort]["exact_lost"] += bool(row["expected"] and row["expected"] == reference["prediction"])
    for cohort in ("prior_native", "prior_golden_synthetic"):
        for counts in scope[cohort].values():
            counts.pop("exact_offered", None)
    result = {"round": number, "hypothesis": spec["hypothesis"], "status": "measured", "metrics": {},
              "device": "cpu", "updated_at": now(), "release_eligible": False,
              "phase": "Saved retrospective review-only behavior and retained prior exact outcomes",
              "paired_review_replay": {
                  "threshold": cutoff, "scores": scope, "changes": changes,
                  "groups": {cohort: len(values) for cohort, values in groups.items()},
              }}
    write_json(folder / f"result-{number:02}.json", result)
    page(TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html", session, result)


if __name__ == "__main__":
    main()
