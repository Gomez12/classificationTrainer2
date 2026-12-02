"""Review matched duplicate-caption triplets on a frozen numeric score book."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from framework.methodology.state import ROOT, digest, read_json, write_json
from teacher_five_scope import decision
from teacher_wide_calibration import assess
from teacher_wide_order_stability import pair


def summary(source, outcomes, class_margin, review_margin):
    triplets = defaultdict(list)
    for row, outcome in zip(source, outcomes, strict=True):
        if (row["id"], row["expected"], row["paths"]) != (outcome["id"], outcome["expected"], outcome["paths"]):
            raise ValueError("The review board differs from the frozen source")
        triplets[row["context_group"]].append((row["expected"], decision(outcome, class_margin, review_margin)))
    counts = Counter(groups=len(triplets), both_exact=0, all_correct=0, opposite_context=0)
    adverse = {}
    for group, values in triplets.items():
        expected = [path for path, _ in values if path]
        if len(values) != 3 or len(expected) != 2 or len(set(expected)) != 2:
            raise ValueError("A context group needs two distinct eligible outcomes and one review")
        both_exact = all(issued == path for path, issued in values if path)
        review = all(issued is None for path, issued in values if not path)
        opposite = sum(bool(path) and issued in expected and issued != path for path, issued in values)
        counts.update(both_exact=both_exact, all_correct=both_exact and review, opposite_context=opposite)
        if not (both_exact and review):
            adverse[group] = [{"expected": path, "issued": issued} for path, issued in values]
    return {"groups": counts, "cases": assess(outcomes, "combined", (0., class_margin, review_margin)),
            "missed_triplets": adverse}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = read_json(parser.parse_args().config)
    for filename, checksum in config["inputs"].items():
        if digest(ROOT / filename) != checksum:
            raise ValueError(f"Input changed: {filename}")
    scorebook = read_json(ROOT / config["scorebook"])
    cohort = config["cohort"]
    original = scorebook["panels"][cohort]["cases"]
    alternate = scorebook["panels"][cohort + "-alternate"]["cases"]
    source = read_json(ROOT / config["source"])
    reports = {}
    for arm in config["arms"]:
        outcomes = pair(original, alternate, arm, 0.5)
        settings = config.get("settings", [[0.5, 1.5]]) if arm != "reference" else [[0.5, 1.5]]
        reports[arm] = [summary(source, outcomes, *setting) | {"margins": setting} for setting in settings]
    write_json(ROOT / config["output"], {"cohort": cohort, "adapters": scorebook["adapters"], "reports": reports})


if __name__ == "__main__":
    main()
