"""Seal the paired classification and timing measurements for a complete DirtyInput benchmark."""

import argparse
from collections import Counter, defaultdict
from math import comb
from pathlib import Path
from statistics import mean, median
from time import monotonic

from framework.datasets.registry import read_jsonl
from framework.experiments.runner import now
from framework.methodology.state import ROOT, digest, identifier, read_json, write_json
from long_trial import TASK, page
from source_route_replay_trial import count_outcome


ARMS = ("reference", "challenger")
EVIDENCE = ("group", "expected", "validation_status")
OUTCOME = ("status", "prediction", "candidates")


def fingerprint(row, columns):
    return tuple(row[key] for key in columns)


def archive_rows(trace, directory):
    path = (ROOT / trace["path"]).resolve()
    if not path.is_relative_to(directory.resolve()) or digest(path) != trace["sha256"]:
        raise ValueError("Source classification evidence differs from its reviewed trace")
    yield from read_jsonl(path)


def scores(rows):
    counts = Counter()
    groups = defaultdict(list)
    seconds = []
    for row in rows:
        count_outcome(counts, row)
        seconds.append(row["latency_seconds"])
        if row["expected"]:
            groups[row["group"]].append(row["expected"] == row["prediction"])
    return {
        "records": counts["cases"], "eligible": counts["eligible"], "correct": counts["correct"],
        "wrong": counts["wrong"], "eligible_classified": counts["correct"] + counts["wrong"],
        "exact_offered": counts["exact_offered"], "review_controls": counts["control"],
        "appropriate_reviews": counts["control_review"], "technical_errors": counts["technical_errors"],
        "unresolved": counts["unresolved"], "unresolved_issued": counts["unresolved_issued"],
        "groups": len({row["group"] for row in rows}), "eligible_groups": len(groups),
        "group_weighted_exact": mean(map(mean, groups.values())) if groups else None,
        "median_latency_seconds": median(seconds), "total_latency_seconds": sum(seconds),
    }


def paired_outcome(row):
    if row["validation_status"] == "unresolved":
        return "unresolved_label" if row["prediction"] else "unresolved_review"
    if not row["expected"]:
        return "appropriate_review" if row["status"] == "needs_review" else "missed_review"
    if row["prediction"] == row["expected"]:
        return "exact"
    return "wrong" if row["prediction"] else row["status"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    spec = read_json(args.spec)
    folder = args.spec.parent
    session = read_json(folder / "progress.json")
    declared = spec["benchmark_audit"]
    previous_id = identifier(declared["historical_session"])
    historic_path = TASK / "experiments/evaluations" / f"{previous_id}.json"
    if digest(historic_path) != declared["historical_session_sha256"]:
        raise ValueError("The established benchmark archive changed")
    historical = read_json(historic_path)
    old = {}
    panels = {}
    old_source_runs = {}
    for source in declared["historical_rounds"]:
        run = historical["rounds"][source - 1]
        config = read_json(TASK / "experiments/configs" / f"{previous_id}-{source:02}.json")
        if (run["status"] != "measured" or not run.get("teacher_review")
                or config["sample_seed"] != spec["sample_seed"]
                or run["standalone_bundle"] != declared["bundles"]["reference"]
                or set(panels) & set(config["panels"])):
            raise ValueError("The historical benchmark does not define the same sealed reference")
        panels.update(config["panels"])
        old_source_runs[source] = run["diagnostics"]
        for row in archive_rows(run["diagnostics"], ROOT / ".artifacts" / previous_id):
            if row["method"] != "reference":
                continue
            key = row["suite"], row["id"]
            if key in old:
                raise ValueError("The historical benchmark includes a repeated article in a panel")
            old[key] = row
    if Counter(panel for panel, _ in old) != {panel: goal["count"] for panel, goal in panels.items()}:
        raise ValueError("The historical archive does not cover the declared panel quotas")

    pairs = defaultdict(dict)
    new_source_runs = {}
    duplicates = Counter()
    for source in declared["current_rounds"]:
        run = session["rounds"][source - 1]
        config = read_json(TASK / "experiments/configs" / f"{spec['session']}-{source:02}.json")
        if (run["status"] not in {"measured", "partial"} or not run.get("teacher_review")
                or run["standalone_bundle"] != declared["bundles"]["reference"]
                or run["challenger_bundle"] != declared["bundles"]["challenger"]
                or run["device"] != declared["device"] or config["sample_seed"] != spec["sample_seed"]):
            raise ValueError("The paired runs must use the reviewed packages, seed and device")
        if any(goal["native_review"] != panels[name]["native_review"] for name, goal in config["panels"].items()):
            raise ValueError("A current evaluation panel has a different data hash")
        new_source_runs[source] = run["diagnostics"]
        source_keys = set()
        for row in archive_rows(run["diagnostics"], folder):
            key = row["suite"], row["id"]
            arm = row["method"]
            if key not in old or arm not in ARMS or (key, arm) in source_keys:
                raise ValueError("Unexpected or repeated source decision within a run")
            if fingerprint(row, EVIDENCE) != fingerprint(old[key], EVIDENCE):
                raise ValueError("The same source article has a different group or expected outcome")
            source_keys.add((key, arm))
            if prior := pairs[key].get(arm):
                if fingerprint(row, OUTCOME) != fingerprint(prior, OUTCOME):
                    raise ValueError("Overlapping decisions differ between runs")
                duplicates[arm] += 1
            else:
                pairs[key][arm] = row
        if len(source_keys) != 2 * sum(panel["paired"] for panel in run["panels"].values()):
            raise ValueError("A source trace does not match the completed pair count")
    if pairs.keys() != old.keys() or any(pair.keys() != set(ARMS) for pair in pairs.values()):
        raise ValueError("The current pair set does not completely cover the previous benchmark")
    if duplicates["reference"] != duplicates["challenger"] or monotonic() >= args.deadline - 7:
        raise ValueError("Paired audit stopped before complete verification")

    transitions = Counter()
    historical_matches = Counter()
    for key, pair in pairs.items():
        before, after = (pair[arm] for arm in ARMS)
        transitions[" -> ".join(map(paired_outcome, (before, after)))] += 1
        for name, columns in (("status_and_leaf", OUTCOME[:2]), ("status_leaf_and_shortlist", OUTCOME)):
            historical_matches[name] += fingerprint(before, columns) == fingerprint(old[key], columns)
    totals = {arm: scores([pair[arm] for pair in pairs.values()]) for arm in ARMS}
    changes = Counter()
    for pair in pairs.values():
        before, after = (pair[arm] for arm in ARMS)
        if before["expected"]:
            b, a = (paired_outcome(row) == "exact" for row in (before, after))
            changes["gained"] += a and not b
            changes["lost"] += b and not a
    gained, lost = changes["gained"], changes["lost"]
    changed = gained + lost
    probability = min(1, 2 * sum(comb(changed, k) for k in range(min(gained, lost) + 1)) / 2 ** changed)
    by_panel = {name: {
        "label": goal["label"], "dataset_sha256": goal["native_review"]["sha256"],
        **{arm: scores([pair[arm] for (panel, _), pair in pairs.items() if panel == name]) for arm in ARMS},
    } for name, goal in panels.items()}
    receipt = {
        "title": "Current packages on the established DirtyInput benchmark", "session": spec["session"],
        "round": spec["round"], "recorded_at": now(), **declared["bundles"], "device": declared["device"],
        "sources": len(panels), "totals": totals, "panels": by_panel, "duplicates_excluded": duplicates["reference"],
        "evaluation_groups": totals["reference"]["groups"], "eligible_evaluation_groups": totals["reference"]["eligible_groups"],
        "group_weighted_exact": {arm: totals[arm]["group_weighted_exact"] for arm in ARMS},
        "native_latency": {arm: totals[arm]["median_latency_seconds"] for arm in ARMS},
        "article_outcome_transitions": transitions, "exact_changes": changes,
        "paired_exact_two_sided_probability": probability,
        "historical_matches": historical_matches, "historic_archive_sha256": declared["historical_session_sha256"],
        "previous_source_traces": old_source_runs, "source_traces": new_source_runs,
        "scope": "Actual DirtyInput, provisional Teacher references, and matched article identifiers. This historical cohort is development evidence. The paired article test is descriptive; related articles can be correlated.",
        "release_eligible": False,
    }
    number = spec["round"]
    receipt_path = TASK / "experiments/evaluations" / f"{spec['session']}-position-balanced-native-{number:02}.json"
    write_json(receipt_path, receipt)
    result = {"round": number, "hypothesis": spec["hypothesis"], "status": "measured",
              "phase": "Verified complete matched DirtyInput benchmark and saved source-level measurements",
              "metrics": {}, "totals": totals, "historical_matches": historical_matches, "exact_changes": changes,
              "receipt": {"path": receipt_path.relative_to(TASK).as_posix(), "sha256": digest(receipt_path)},
              "release_eligible": False, "finished_at": now(), "updated_at": now()}
    write_json(folder / f"result-{number:02}.json", result)
    page(TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html", session, result)


if __name__ == "__main__":
    main()
