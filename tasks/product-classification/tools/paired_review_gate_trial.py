"""Replay explicit review when the fitted comparator rejects both official choices."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from framework.experiments.runner import now
from framework.methodology.state import read_json, write_json
from long_trial import TASK, page
from position_balanced_fidelity_trial import measured_rows
from source_route_replay_trial import count_outcome


def review_choice(outcome, scores, threshold):
    if outcome["status"] == "classified" and scores and scores[2] - max(scores[:2]) >= threshold:
        return {**outcome, "status": "needs_review", "prediction": None, "reason": "no_supported_candidate"}
    return outcome


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True, type=Path)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--deadline", required=True, type=float)
    args = parser.parse_args()
    spec = read_json(args.spec)
    folder, number = args.spec.parent, spec["round"]
    session = read_json(folder / "progress.json")
    controls = spec["paired_review_gate"]
    threshold = controls["threshold"]
    if threshold != controls["comparison_margin"] or threshold <= 0:
        raise ValueError("Review and replacement must share the sealed relative decision margin")
    scores = defaultdict(lambda: defaultdict(Counter))
    changes = defaultdict(Counter)
    groups = defaultdict(set)
    arm = controls["adapter"]
    for item in controls["source_rounds"]:
        source = session["rounds"][item["round"] - 1]
        if (source["diagnostics"]["sha256"] != item["trace_sha256"]
                or source["threshold"] != threshold or source["checkpoints_evaluated"][arm] != controls["checkpoint"]):
            raise ValueError("The monitored pair choices and fixed checkpoint do not match")
        rows = measured_rows(folder, source)
        if len(rows) != source["paired_adapter_comparison"]["counts"]["articles"]:
            raise ValueError("The particular score replay is incomplete")
        for row in rows.values():
            scope = "golden_synthetic" if row["validation_status"] is None else "native"
            key = f'{item["label"]}_{scope}'
            groups[key].add(row["group"])
            original = row["outputs"]["unadapted"]
            adapted = row["outputs"][arm]
            measurements = row["scoring"].get(arm)
            chosen = review_choice(adapted, measurements["scores"] if measurements else None, threshold)
            for name, outcome in (("unadapted", original), ("fitted", adapted), ("explicit_review", chosen)):
                count_outcome(scores[key][name], {**row, **outcome, "candidates": row["choices"]})
            if chosen is not adapted:
                changes[key]["withdrawals"] += 1
                if row["expected"]:
                    changes[key]["withdrawn_exact" if row["expected"] == adapted["prediction"] else "withdrawn_wrong"] += 1
                elif row["validation_status"] == "unresolved":
                    changes[key]["unresolved_withdrawals"] += 1
                else:
                    changes[key]["review_controls_recovered"] += 1
    result = {"round": number, "hypothesis": spec["hypothesis"], "status": "measured", "metrics": {},
              "device": "cpu", "updated_at": now(), "release_eligible": False,
              "phase": "Saved retrospective gate outcomes, labels withdrawn and preserved exact results",
              "paired_review_replay": {"threshold": threshold, "scores": scores, "changes": changes,
                                       "groups": {name: len(values) for name, values in groups.items()}}}
    write_json(folder / f"result-{number:02}.json", result)
    page(TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html", session, result)


if __name__ == "__main__":
    main()
