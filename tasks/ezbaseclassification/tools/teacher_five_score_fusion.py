"""Test matched numeric-score fusion using existing two-order score books."""

import argparse
from collections import Counter
from itertools import product
from pathlib import Path
from time import perf_counter

from framework.methodology.state import ROOT, digest, read_json, write_json
from teacher_five_scope import decision
from teacher_wide_order_stability import pair


def aligned(book, name, arm):
    original = book["panels"][name]["cases"]
    alternate = book["panels"][name + "-alternate"]["cases"]
    return pair(original, alternate, arm, 0.5)


def choices(row):
    values = row["scores"]["combined"]
    index = max(range(1, len(values)), key=values.__getitem__)
    return row["paths"][index - 1]


def transformed(before, candidate, weight):
    scores = [(1 - weight) * a + weight * b
              for a, b in zip(before["scores"]["combined"], candidate["scores"]["combined"], strict=True)]
    return {**before, "scores": {"combined": scores}}


def evaluate(rows, method, weight, class_margin, review_margin):
    measures = Counter(eligible=0, exact=0, wrong=0, abstained=0, controls=0, reviewed=0)
    few_changes = []
    for before, candidate, fused, existing, consensus in rows:
        expected = before["expected"]
        if method == "fusion":
            outcome = decision(fused[weight], class_margin, review_margin)
        elif method == "same-top":
            outcome = existing
            if existing is None and consensus:
                outcome = decision(candidate, class_margin, review_margin)
        elif method == "reference":
            outcome = existing
        else:
            raise ValueError(f"Unknown decision method: {method}")
        if expected:
            measures.update(eligible=1, exact=outcome == expected, wrong=outcome not in (None, expected),
                            abstained=outcome is None)
        else:
            measures.update(controls=1, reviewed=outcome is None)
        if outcome != existing:
            few_changes.append({"id": before["id"], "expected": expected, "baseline": existing, "challenger": outcome})
    return {"metrics": measures, "changes": few_changes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = read_json(parser.parse_args().config)
    for path, checksum in config["inputs"].items():
        if digest(ROOT / path) != checksum:
            raise ValueError(f"Input changed: {path}")
    started = perf_counter()
    before, after = (read_json(ROOT / config[name]) for name in ("baseline_scores", "challenger_scores"))
    if (before["width"], before["catalog"]) != (after["width"], after["catalog"]):
        raise ValueError("Catalog or candidate width changed")
    baseline, challenger = before["adapters"]["reference"], after["adapters"][config["challenger_arm"]]
    if baseline != config["reference"] or challenger != config["challenger"]:
        raise ValueError("Checkpoint changed")
    board, count = {}, 0
    methods = [("reference", 0., .5, 1.5)]
    if setting := config.get("locked_setting"):
        methods.append(tuple(setting))
    else:
        methods.extend(("fusion", *setting) for setting in product(
            config["weights"], config["class_margins"], config["review_margins"]))
        methods.extend(("same-top", 0., *margins) for margins in product(
            config["class_margins"], config["review_margins"]))
    for name in config["cohorts"]:
        rows = []
        prior = aligned(before, name, "reference")
        subsequent = aligned(after, name, config["challenger_arm"])
        for incumbent, adapted in zip(prior, subsequent, strict=True):
            fields = ("id", "expected", "paths")
            if any(incumbent[key] != adapted[key] for key in fields):
                raise ValueError("The models must score the same candidate board")
            fusions = {weight: transformed(incumbent, adapted, weight)
                       for method, weight, _, _ in methods if method == "fusion"}
            rows.append((incumbent, adapted, fusions, decision(incumbent), choices(incumbent) == choices(adapted)))
        board[name] = [evaluate(rows, *setting) | {"setting": setting} for setting in methods]
        count += len(rows)
    elapsed = perf_counter() - started
    write_json(ROOT / config["output"], {"cohorts": board, "paired_cases": count,
        "sequential_cases_per_minute": 60 * count / elapsed, "seconds": elapsed})


if __name__ == "__main__":
    main()
