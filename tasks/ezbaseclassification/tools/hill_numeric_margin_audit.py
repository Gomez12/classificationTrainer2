"""Separate retrieval omissions, ranking errors, and review deferrals on development traces."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from time import monotonic

from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_confidence_fit import rows
from hill_model import assert_inputs
from teacher import FOLDER, update_current


def best_path(paths, scores):
    order = sorted(range(1, len(scores)), key=scores.__getitem__, reverse=True)
    if not order:
        return None, None, None
    best = order[0]
    lead = scores[best] - scores[order[1]] if len(order) > 1 else float("inf")
    return paths[best - 1], lead, scores[best] - scores[0]


def classify_numeric(paths, scores, margin, review_margin):
    answer, lead, review_lead = best_path(paths, scores)
    if answer and lead >= margin and review_lead >= review_margin and (review_margin < 0 or review_lead > 0):
        return answer
    return None


def audit(cases, rules):
    counts = defaultdict(Counter)
    examples = []
    for row in cases:
        expected, paths = row["expected"], row["paths"]
        for arm, result in row["arms"].items():
            scores = result["scores"]
            if len(scores) != len(paths) + 1:
                raise ValueError("The archived scores do not cover the exact supplied catalog menu")
            top, lead, review_lead = best_path(paths, scores)
            for _, margin, review_margin in rules:
                choice = classify_numeric(paths, scores, margin, review_margin)
                outcome = counts[(arm, margin, review_margin)]
                outcome.update({"eligible": int(bool(expected)), "exact": int(bool(expected and choice == expected)),
                                "wrong": int(bool(expected and choice and choice != expected)),
                                "controls": int(not expected), "reviewed_controls": int(not expected and not choice),
                                "offered_exact": int(bool(expected and expected in paths)),
                                "ranking_exact": int(bool(expected and top == expected))})
                if expected and top == expected and not choice:
                    blocked_by_review = review_lead < review_margin or (review_margin >= 0 and review_lead == 0)
                    outcome.update({"exact_blocked_by_review": int(blocked_by_review),
                                    "exact_blocked_by_sibling": int(lead < margin)})
            if expected and top == expected and not result["prediction"] and len(examples) < 18:
                examples.append({"id": row["id"], "group": row["group"], "cohort": row["cohort"], "arm": arm,
                                 "expected": expected, "candidate_gap": lead, "review_gap": review_lead})
    return {arm: {label: counts[(arm, margin, review)] for label, margin, review in rules}
            for arm in sorted({key[0] for key in counts})}, examples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    config = read_json(args.config)
    assert_inputs(config)
    started = monotonic()
    cases = [row for descriptor in config["traces"] for row in rows(descriptor) if not row["cohort"].startswith("wd40")]
    if len(cases) != len({row["id"] for row in cases}):
        raise ValueError("Development traces contain overlapping case identities")
    results = {}
    for cohort in {row["cohort"] for row in cases} | {"all"}:
        selected = [row for row in cases if cohort == "all" or row["cohort"] == cohort]
        metrics, examples = audit(selected, config["rules"])
        results[cohort] = {"records": len(selected), "groups": len({row["group"] for row in selected}),
                           "families": len({row["expected"].rpartition("/")[0] for row in selected if row["expected"]}),
                           "metrics": metrics, "examples": examples}
    output = FOLDER / f"{config['id']}.json"
    seconds = monotonic() - started
    write_json(output, {"seconds": seconds, "cohorts": results})
    update_current(phase=f"Separated ranking and deferral errors on {len(cases)} paired development products",
                   device="cpu", hill_metrics={"paired cases": len(cases), "pairs per minute": len(cases) * 60 / seconds},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)})


if __name__ == "__main__":
    main()
