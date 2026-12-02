"""Test a bounded search-rank prior on matched, path-aligned numeric scores."""

import argparse
from collections import defaultdict
from math import log2
from pathlib import Path
from time import perf_counter

from framework.methodology.state import ROOT, digest, read_json, write_json
from teacher_five_scope import decision
from teacher_wide_calibration import assess
from teacher_wide_order_stability import pair


def boost(row, weight):
    review, *choices = row["scores"]["combined"]
    adjusted = [score + weight / log2(2 + rank) for rank, score in enumerate(choices)]
    return {**row, "scores": {"combined": [review, *adjusted]}}


def retain_review(row):
    scores = row["scores"]["combined"]
    return {**row, "scores": {"combined": [max(scores), *scores[1:]]}}


def score(rows, weight, class_margin, review_margin, preserve_review=False):
    adjusted = [retain_review(row) if preserve_review and decision(row) is None else boost(row, weight)
                for row in rows]
    setting = (0.0, class_margin, review_margin)
    results = assess(adjusted, "combined", setting)
    groups = defaultdict(list)
    changes = []
    for baseline, challenger in zip(rows, adjusted, strict=True):
        expected = baseline["expected"]
        before, after = decision(baseline), decision(challenger, class_margin, review_margin)
        if expected:
            groups[expected.rsplit("/", 1)[0]].append(after == expected)
        if before != after:
            changes.append({"id": baseline["id"], "expected": expected, "baseline": before, "challenger": after})
    results["group_weighted_exact"] = sum(sum(group) / len(group) for group in groups.values()) / len(groups)
    return {"metrics": results, "changes": changes, "families": len(groups)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = read_json(parser.parse_args().config)
    for name, checksum in config["inputs"].items():
        if digest(ROOT / name) != checksum:
            raise ValueError(f"Input changed: {name}")
    started = perf_counter()
    output = {}
    total = 0
    for name, source in config["panels"].items():
        original, alternate = (read_json(ROOT / source[key][0]) for key in ("original", "alternate"))
        if any(result["adapters"]["reference"] != config["reference"] or result["catalog"] != config["catalog_version"]
               or result["width"] != 200 for result in (original, alternate)):
            raise ValueError("Saved score boards differ from the incumbent model or catalog")
        rows = pair(original["panels"][source["original"][1]]["cases"],
                    alternate["panels"][source["alternate"][1]]["cases"], "reference", 0.5)
        rows = [row for row in rows if row["id"] not in source.get("excluded_ids", ())]
        if len({row["id"] for row in rows}) != len(rows):
            raise ValueError("A case identity repeats in the panel")
        total += len(rows)
        output[name] = {setting["name"]: score(rows, setting["weight"], setting["class_margin"],
                                               setting["review_margin"], setting.get("preserve_review", False))
                        for setting in config["settings"]}
    elapsed = perf_counter() - started
    write_json(ROOT / config["output"], {"paired_cases": total, "seconds": elapsed,
        "paired_cases_per_minute": total * 60 / elapsed, "panels": output})


if __name__ == "__main__":
    main()
