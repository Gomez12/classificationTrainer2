"""Measure when a fixed 200-choice reference can skip its alternate ordering."""

import argparse
from collections import Counter
from itertools import product
from pathlib import Path

from framework.methodology.state import ROOT, digest, read_json, write_json
from teacher_wide_calibration import measured_gaps
from teacher_wide_order_stability import pair
from teacher_wide_numeric import WIDTH


def choice(favorite, class_gap, review_gap, settings):
    if class_gap > 0 and class_gap >= settings["class_margin"] and review_gap > 0 and review_gap >= settings["review_margin"]:
        return favorite
    return None


def compare(original, alternate, arm, settings, gates):
    combined = pair(original, alternate, arm, settings["weight"])
    first, second = [list(measured_gaps(rows, name)) for rows, name in ((original, arm), (combined, "combined"))]
    totals = Counter(exact=0, wrong=0, eligible=0, abstained=0, reviewed=0, controls=0, second_pass=0)
    output = []
    for primary, blended in zip(first, second, strict=True):
        expected, favorite, class_gap, review_gap, _ = primary
        confident_issue = class_gap >= gates["class_gap"] and review_gap >= gates["review_gap"]
        confident_review = review_gap <= -gates["review_strength"]
        reuse = confident_issue or confident_review
        data = primary if reuse else blended
        result = choice(data[1], data[2], data[3], settings)
        totals.update(second_pass=not reuse)
        if expected:
            totals.update(eligible=1, exact=result == expected, wrong=result is not None and result != expected,
                          abstained=result is None)
        else:
            totals.update(controls=1, reviewed=result is None)
        output.append({"path": result, "second_pass": not reuse})
    return totals, output


def analyze(config, original, rotated, arm):
    full_gate = {"class_gap": float("inf"), "review_gap": float("inf"), "review_strength": float("inf")}
    reference, _ = compare(original, rotated, arm, config["decision"], full_gate)
    measures = []
    values = config["grid"]
    for current in product(values["class_gap"], values["review_gap"], values["review_strength"]):
        gates = dict(zip(("class_gap", "review_gap", "review_strength"), current, strict=True))
        metrics, _ = compare(original, rotated, arm, config["decision"], gates)
        measures.append({"gate": gates, "counts": metrics})
    return {"full": reference, "alternatives": measures}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = read_json(parser.parse_args().config)
    for name, checksum in config["inputs"].items():
        if digest(ROOT / name) != checksum:
            raise ValueError(f"Experiment input changed: {name}")
    if config["width"] != WIDTH:
        raise ValueError("Expected a fixed 200-candidate shortlist")
    initial = read_json(ROOT / config["initial_scores"])
    alternate = read_json(ROOT / config["alternate_scores"])
    if initial["adapters"] != alternate["adapters"] or initial["catalog"] != alternate["catalog"]:
        raise ValueError("Cached decisions belong to different adapter or catalog fingerprints")
    first = initial["panels"][config["panel"]]["cases"]
    second = alternate["panels"][config["panel"]]["cases"]
    write_json(ROOT / config["output"], analyze(config, first, second, config["arm"]))


if __name__ == "__main__":
    main()
