"""Fit a small listwise ranker on stored semantic classifier scores."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from math import exp

from semantic import ABSTAIN, ASSETS, TASK, digest, read_tsv

DEFAULT_WEIGHTS = (1.0, 1.0, 0.0)
FOLDS = 5


def candidates(row, depth, adaptive=False):
    menu = [*row["menu"][:depth], ABSTAIN]
    similarities = row["similarities"][:depth]
    center = sum(similarities) / len(similarities)
    raw_scores = [*row["verifier_scores"][:depth], row["verifier_scores"][-1]]
    mean_score = sum(raw_scores) / len(raw_scores)
    features = [(score - mean_score, 8 * (similarity - center), 0.0)
                for score, similarity in zip(raw_scores[:-1], similarities, strict=True)]
    features.append((raw_scores[-1] - mean_score, 0.0, 1.0))
    if adaptive:
        retrieval_gap = 8 * (similarities[0] - similarities[1])
        best, second = sorted(raw_scores[:-1], reverse=True)[:2]
        verifier_gap = best - second
        features = [(*vector, vector[1] * retrieval_gap, vector[0] * verifier_gap)
                    for vector in features]
    return menu, features


def dot(weights, features):
    return sum(weight * feature for weight, feature in zip(weights, features, strict=True))


def fit(cases):
    examples = [(menu.index(gold), features) for gold, menu, features in cases if gold in menu]
    if not examples:
        raise ValueError("The training folds contain no reachable labels")
    origin_weights = DEFAULT_WEIGHTS + (0.0,) * (len(examples[0][1][0]) - len(DEFAULT_WEIGHTS))
    weights = origin_weights
    for _ in range(100):
        gradient = [0.0] * len(weights)
        for gold, features in examples:
            scores = [dot(weights, vector) for vector in features]
            maximum = max(scores)
            probabilities = [exp(value - maximum) for value in scores]
            normalizer = sum(probabilities)
            for index, (probability, vector) in enumerate(zip(probabilities, features, strict=True)):
                residual = probability / normalizer - (index == gold)
                for axis, value in enumerate(vector):
                    gradient[axis] += residual * value
        weights = tuple(weight - 0.05 * (delta / len(examples) + 0.2 * (weight - origin))
                        for weight, delta, origin in zip(weights, gradient, origin_weights, strict=True))
    return weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path)
    parser.add_argument("panel", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--adaptive", action="store_true")
    args = parser.parse_args()
    output = (TASK / args.output).resolve()
    if not output.is_relative_to(ASSETS / "sessions"):
        raise ValueError("Write evaluation under task sessions")
    score_path = TASK / args.scores
    scored_rows = json.loads(score_path.read_text())["rows"]
    stored = {row["source_group"]: row for row in scored_rows}
    reviewed = read_tsv(args.panel)
    if len(stored) != len(scored_rows) or len({row["source_group"] for row in reviewed}) != len(reviewed):
        raise ValueError("Expected one record per supplier product group")
    rows = []
    runtime_decisions = {}
    for row in reviewed:
        previous = stored[row["source_group"]]
        if any(previous[key] != row[key] for key in ("brick", "supplier_id", "evidence")):
            raise ValueError("The cached evidence or label differs from the reviewed panel")
        supplier = row["supplier_id"].encode("utf-8", errors="surrogateescape")
        fold = int.from_bytes(sha256(supplier).digest()[:4]) % FOLDS
        rows.append((fold, row["source_group"], row["brick"], *candidates(previous, 24, args.adaptive)))
        if "runtime_prediction" in previous:
            runtime_decisions[row["source_group"]] = previous["runtime_prediction"]
    totals = Counter(baseline=0, challenger=0, wins=0, losses=0)
    predictions = []
    folds = []
    comparator = DEFAULT_WEIGHTS + ((0.0, 0.0) if args.adaptive else ())
    for fold in range(FOLDS):
        weights = fit((gold, menu, features) for index, _, gold, menu, features in rows if index != fold)
        test = [(group, gold, menu, features) for index, group, gold, menu, features in rows if index == fold]
        folds.append({"fold": fold, "groups": len(test), "weights": weights})
        for group, gold, menu, features in test:
            baseline = menu[max(range(len(menu)), key=lambda i: dot(comparator, features[i]))]
            challenger = menu[max(range(len(menu)), key=lambda i: dot(weights, features[i]))]
            totals["baseline"] += baseline == gold
            totals["challenger"] += challenger == gold
            totals["wins"] += baseline != gold == challenger
            totals["losses"] += baseline == gold != challenger
            predictions.append({"group": group, "gold": gold, "baseline": baseline, "challenger": challenger})
    result = {"n": len(rows), **totals, "folds": folds, "panel_sha256": digest(TASK / args.panel),
              "scores_sha256": digest(score_path), "predictions": predictions}
    if runtime_decisions:
        if len(runtime_decisions) != len(rows):
            raise ValueError("Runtime decisions must be present for all groups or none")
        result["runtime_baseline_disagreements"] = sum(
            row["baseline"] != runtime_decisions[row["group"]] for row in predictions
        )
    fitted = fit((gold, menu, features) for _, _, gold, menu, features in rows)
    if fitted[0] > 0:
        result["fitted_runtime_parameters"] = {
            "rerank_weight": 8 * fitted[1] / fitted[0],
            "abstain_logit_bias": fitted[2] / fitted[0],
        }
    if args.adaptive:
        result["adaptive_weights"] = fitted
        result.pop("fitted_runtime_parameters", None)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print({key: value for key, value in result.items() if key != "predictions"})


if __name__ == "__main__":
    main()
