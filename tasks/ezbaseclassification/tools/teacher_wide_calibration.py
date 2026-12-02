"""Audit separate review and class separation thresholds on frozen numeric scores."""

import argparse
from collections import Counter
from pathlib import Path

from framework.methodology.state import ROOT, digest, read_json, write_json
from teacher_wide_numeric import WIDTH


def measured_gaps(rows, arm):
    for row in rows:
        expected, paths, scores = row["expected"], row["paths"], row["scores"][arm]
        if len(paths) != WIDTH or len(scores) != WIDTH + 1:
            raise ValueError("Expected exactly 200 path scores plus review")
        first, second = sorted(range(1, WIDTH + 1), key=scores.__getitem__, reverse=True)[:2]
        yield expected, paths[first - 1], scores[first] - scores[second], scores[first] - scores[0], expected in paths


def assess_gaps(gaps, setting):
    offset, minimum_class, minimum_review = setting
    totals = Counter(eligible=0, exact=0, wrong=0, abstained=0, controls=0, reviewed=0,
                     best_catalog_path=0, candidate_available=0)
    for expected, favorite, class_gap, review_gap, offered in gaps:
        review_gap -= offset
        issued = class_gap > 0 and class_gap >= minimum_class and review_gap > 0 and review_gap >= minimum_review
        if expected:
            totals.update(eligible=1, exact=issued and favorite == expected, abstained=not issued,
                          wrong=issued and favorite != expected, best_catalog_path=favorite == expected,
                          candidate_available=offered)
        else:
            totals.update(controls=1, reviewed=not issued)
    return totals


def assess(rows, arm, setting):
    return assess_gaps(measured_gaps(rows, arm), setting)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = read_json(parser.parse_args().config)
    for path, checksum in config["inputs"].items():
        if digest(ROOT / path) != checksum:
            raise ValueError(f"Experiment input changed: {path}")
    if config["width"] != WIDTH:
        raise ValueError("Expected 200 candidates")
    stats = {}
    for name, source in config["scores"].items():
        result = read_json(ROOT / source["path"])
        stats[name] = {}
        for scope, panel in result["panels"].items():
            gaps = list(measured_gaps(panel["cases"], source["arm"]))
            stats[name][scope] = [
                {"setting": {"review_offset": offset, "class_margin": class_gap, "review_margin": review_gap},
                 **assess_gaps(gaps, (offset, class_gap, review_gap))}
                for offset, class_gap, review_gap in config["settings"]]
    write_json(ROOT / config["output"], {"width": WIDTH, "measurements": stats})


if __name__ == "__main__":
    main()
