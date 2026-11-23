"""Measure review-preserving alternatives on recorded full-shortlist model scores."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from framework.experiments.runner import now
from framework.methodology.state import read_json, write_json
from long_trial import TASK, page
from position_balanced_fidelity_trial import measured_rows
from source_route_replay_trial import count_outcome


def published_choice(reference, proposal, new_margin):
    """Preserve the original outcome when weak evidence supports a different issued label."""
    if (proposal["status"] == "classified" and proposal["prediction"] != reference["prediction"]
            and (proposal["margin"] is None or proposal["margin"] < new_margin)):
        return reference
    return proposal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    spec = read_json(args.spec)
    number, folder = spec["round"], args.spec.parent
    session = read_json(folder / "progress.json")
    policy = spec["shortlist_margin_replay"]
    prior = session["rounds"][policy["source_round"] - 1]
    if (prior["standalone_bundle"] != policy["bundle"]
            or prior["diagnostics"]["sha256"] != policy["trace_sha256"]):
        raise ValueError("The scored development evidence has a different origin")
    rows = measured_rows(folder, prior)
    if len(rows) != prior["shortlist_prefix"]["counts"]["articles"]:
        raise ValueError("Incomplete full-list score trace")
    controls = policy["candidate_margins"]
    if (len(set(controls)) != len(controls) or any(not 1 < value <= 6 for value in controls)):
        raise ValueError("Expected a unique set of bounded relative score thresholds")
    counts = defaultdict(Counter)
    changes = defaultdict(Counter)
    source_counts = defaultdict(lambda: defaultdict(Counter))
    for row in rows.values():
        reference, balanced = (row["arms"][arm] for arm in ("reference", "balanced"))
        results = {"reference": reference, "balanced": balanced, **{
            str(threshold): published_choice(reference, balanced, threshold) for threshold in controls
        }}
        for name, published in results.items():
            outcome = {**row, **published, "candidates": row["options"]}
            count_outcome(counts[name], outcome)
            count_outcome(source_counts[row["suite"]][name], outcome)
            if row["expected"]:
                before = reference["prediction"] == row["expected"]
                after = published["prediction"] == row["expected"]
                changes[name]["gained"] += after and not before
                changes[name]["lost"] += before and not after
            changes[name]["changed"] += (reference["status"], reference["prediction"]) != (
                published["status"], published["prediction"])
            changes[name]["suppressions"] += name not in {"reference", "balanced"} and published is reference
    expected = prior["shortlist_prefix"]["quality"]
    if any(counts[arm] != expected[arm] for arm in ("reference", "balanced")):
        raise ValueError("The recorded decisions failed to reconstruct their original metrics")
    reference = counts["reference"]
    supported = [threshold for threshold in controls
                 if counts[str(threshold)]["correct"] > reference["correct"]
                 and counts[str(threshold)]["wrong"] <= reference["wrong"]
                 and counts[str(threshold)]["control_review"] >= reference["control_review"]
                 and changes[str(threshold)]["lost"] == 0]
    result = {
        "round": number, "hypothesis": spec["hypothesis"], "status": "measured", "metrics": {},
        "phase": "Saved the exact label, review and coverage trade-offs for each proposed threshold",
        "updated_at": now(), "device": "cpu", "release_eligible": False,
        "shortlist_margin_replay": {"quality": counts, "changes": changes, "sources": source_counts,
                                    "feasible": supported, "records": len(rows)},
    }
    write_json(folder / f"result-{number:02}.json", result)
    page(TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html", session, result)


if __name__ == "__main__":
    main()
