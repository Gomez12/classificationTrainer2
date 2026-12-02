"""Review agreement-based decisions and first-order exits using paired numeric scores."""

import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter

from framework.methodology.state import ROOT, digest, read_json, write_json
from teacher_five_scope import decision
from teacher_wide_order_stability import pair


def order_summary(row):
    scores = row["scores"]["reference"]
    first, second = sorted(range(1, len(scores)), key=scores.__getitem__, reverse=True)[:2]
    return row["paths"][first - 1], scores[first] - scores[second], scores[first] - scores[0]


def apply(first, second, result, setting):
    method, class_floor, review_floor = setting
    path, class_gap, review_gap = first
    if method == "early":
        if class_gap >= class_floor and review_gap >= review_floor:
            return path, True
    elif method == "agreement":
        other_path, other_class_gap, other_review_gap = second
        if (result is None and path == other_path and min(class_gap, other_class_gap) >= class_floor
                and min(review_gap, other_review_gap) >= review_floor):
            return path, False
    elif method == "fragile":
        if result and path != second[0] and max(class_gap, second[1]) <= class_floor:
            return None, False
    elif method != "reference":
        raise ValueError(f"Unknown order policy: {method}")
    return result, False


def measure(cases, setting):
    totals = Counter(exact=0, wrong=0, abstained=0, eligible=0, controls=0, reviewed=0,
                     early_exits=0, decision_changes=0)
    changes = []
    for item, first, second, original in cases:
        outcome, early = apply(first, second, original, setting)
        expected = item["expected"]
        totals.update(early_exits=early, decision_changes=outcome != original)
        if expected:
            totals.update(eligible=1, exact=outcome == expected, wrong=outcome not in (None, expected),
                          abstained=outcome is None)
        else:
            totals.update(controls=1, reviewed=outcome is None)
        if outcome != original:
            changes.append({"id": item["id"], "expected": expected, "baseline": original,
                            "challenger": outcome, "first_path": first[0], "alternate_path": second[0]})
    return {"setting": setting, "metrics": totals, "changes": changes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = read_json(parser.parse_args().config)
    for filename, checksum in config["inputs"].items():
        if digest(ROOT / filename) != checksum:
            raise ValueError(f"Input changed: {filename}")
    started = perf_counter()
    settings = [["reference", 0.5, 1.5], *config["settings"]]
    reports = {}
    count = 0
    for cohort, record in config["cohorts"].items():
        source = read_json(ROOT / record["source"])
        scores = read_json(ROOT / record["scores"])
        if scores["width"] != 200 or scores["adapters"]["reference"] != config["reference"]:
            raise ValueError("The chosen board uses a different incumbent or width")
        original = scores["panels"][cohort]["cases"]
        alternate = scores["panels"][cohort+"-alternate"]["cases"]
        aligned = pair(original, alternate, "reference", 0.5)
        cases = []
        for row, primary, rotated, merged in zip(source, original, alternate, aligned, strict=True):
            if any(row[key] != primary[key] for key in ("id", "expected", "paths")):
                raise ValueError("Score book does not match the selected cohort")
            cases.append((row, order_summary(primary), order_summary(rotated), decision(merged)))
        reports[cohort] = [measure(cases, setting) for setting in settings]
        count += len(cases)
    elapsed = perf_counter() - started
    write_json(ROOT / config["output"], {"cohorts": reports, "seconds": elapsed, "paired_cases": count,
                                        "paired_cases_per_minute": 60 * count / elapsed})


if __name__ == "__main__":
    main()
