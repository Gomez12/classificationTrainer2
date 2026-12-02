"""Evaluate whether retrieval agreement improves numeric classification decisions."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from math import sqrt
from pathlib import Path
from time import monotonic

from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_confidence_fit import rows
from hill_model import assert_inputs
from teacher import FOLDER, update_current


def outcome(paths, scores, rule):
    ordered = range(1, len(scores))
    raw_first = max(ordered, key=scores.__getitem__)
    weight = rule["retrieval_weight"]
    adjusted = [scores[0], *(scores[index] + weight / sqrt(index) for index in ordered)]
    ranked = sorted(ordered, key=adjusted.__getitem__, reverse=True)
    top, runner_up = ranked[:2]
    aligned = raw_first == top == 1
    review_margin = rule["agreement_review_margin"] if aligned else rule["other_review_margin"]
    gap = adjusted[top] - adjusted[0]
    accept = adjusted[top] - adjusted[runner_up] >= rule["sibling_margin"] and gap >= review_margin
    accept &= review_margin < 0 or gap > 0
    return paths[top - 1] if accept else None, [paths[index - 1] for index in ranked[:10]]


def measure(records, rules):
    results = []
    for rule in rules:
        cohorts = defaultdict(Counter)
        for row in records:
            expected = row["expected"]
            predicted, ranked = outcome(row["paths"], row["arms"][rule["arm"]]["scores"], rule)
            variants = set(row.get("possible_leaves", ()))
            annotated = not expected and len(variants) == 2
            for name in ("all", row["cohort"]):
                cohorts[name].update(eligible=int(bool(expected)), exact=int(bool(expected and predicted == expected)),
                                     wrong=int(bool(expected and predicted and predicted != expected)),
                                     controls=int(not expected), reviewed=int(not expected and not predicted),
                                     top_one=int(bool(expected and expected == ranked[0])),
                                     top_ten=int(bool(expected and expected in ranked)),
                                     annotated_reviews=int(annotated),
                                     reviewed_with_both=int(annotated and not predicted and variants <= set(ranked)))
        results.append({"rule": rule, "metrics": cohorts})
    return results


def fold(row, count=3):
    signature = sha256(row["group"].encode()).digest()
    return int.from_bytes(signature[:4], "big") % count


def select(results, baseline):
    prior = baseline["metrics"]["all"]
    allowed = [entry for entry in (baseline, *results)
               if entry["metrics"]["all"]["wrong"] <= prior["wrong"] and
               entry["metrics"]["all"]["reviewed"] >= prior["reviewed"]]

    def priority(entry):
        profile = entry["metrics"]["all"]
        return (profile["exact"], -profile["wrong"], profile["reviewed"], profile["top_ten"], profile["top_one"])

    return max(allowed, key=priority)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    started = monotonic()
    parsed = [row for descriptor in config["traces"] for row in rows(descriptor)]
    if (len(parsed) != len({row["group"] for row in parsed}) or
            any(not row["cohort"].endswith(("development", "exploration")) for row in parsed)):
        raise ValueError("Rule selection requires independent development results")
    baseline_rule = config["baseline"]
    baseline = measure(parsed, [baseline_rule])[0]
    comparisons = measure(parsed, config["rules"])
    selected = select(comparisons, baseline)
    folds = []
    for index in range(3):
        train = [row for row in parsed if fold(row) != index]
        check = [row for row in parsed if fold(row) == index]
        prior = measure(train, [baseline_rule])[0]
        chosen = select(measure(train, config["rules"]), prior)
        folds.append({"fold": index, "groups": len(check),
                      "results": measure(check, [baseline_rule, chosen["rule"]])})
    seconds = monotonic() - started
    output = FOLDER / f"{config['id']}.json"
    write_json(output, {"groups": len(parsed), "seconds": seconds, "baseline": baseline,
                        "selected": selected, "folds": folds, "comparisons": comparisons})
    update_current(phase=f"Replayed retrieval agreement on {len(parsed)} development cases", device="cpu",
                   hill_metrics={"paired cases": len(parsed), "pairs per minute": 60 * len(parsed) / seconds},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)})


if __name__ == "__main__":
    main()
