"""Prepare equivalent candidate permutations or compare aligned candidate score boards."""

import argparse
from itertools import product
from pathlib import Path
from random import Random

from framework.methodology.state import ROOT, digest, read_json, write_json
from teacher_wide_calibration import assess
from teacher_wide_numeric import WIDTH


def rotate(rows, seed):
    bounds = (0, 12, 48, 100, WIDTH)
    result = []
    for row in rows:
        rng = Random(f"{seed}|{row['id']}")
        paths = []
        for low, high in zip(bounds, bounds[1:]):
            band = row["paths"][low:high]
            shift = rng.randrange(1, len(band))
            paths.extend(band[shift:] + band[:shift])
        if len(set(paths)) != WIDTH or set(paths) != set(row["paths"]):
            raise ValueError("Candidate permutation changed the offered catalog paths")
        result.append({**row, "paths": paths})
    return result


def pair(reference, alternate, arm, weight):
    comparisons = []
    for first, second in zip(reference, alternate, strict=True):
        if (first["id"], first["expected"], set(first["paths"])) != (second["id"], second["expected"], set(second["paths"])):
            raise ValueError("The two boards do not have matched identities and menus")
        original = first["scores"][arm]
        other = second["scores"][arm]
        lookup = dict(zip(second["paths"], other[1:], strict=True))
        if len(original) != WIDTH + 1 or len(lookup) != WIDTH:
            raise ValueError("Each score board must contain all options and review")
        aligned = [other[0], *(lookup[path] for path in first["paths"])]
        combined = [(1 - weight) * left + weight * right for left, right in zip(original, aligned, strict=True)]
        comparisons.append({**first, "scores": {"combined": combined}})
    return comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = read_json(parser.parse_args().config)
    for path, checksum in config["inputs"].items():
        if digest(ROOT / path) != checksum:
            raise ValueError(f"Experiment input changed: {path}")
    if config["width"] != WIDTH:
        raise ValueError("Expected 200 catalog candidates")
    output = ROOT / config["output"]
    if config["operation"] == "freeze":
        rows = read_json(ROOT / config["panel"])
        write_json(output, rotate(rows, config["seed"]))
        return
    result = read_json(ROOT / config["scores"])
    reference = read_json(ROOT / config["reference_scores"])
    if reference["adapters"] != result["adapters"] or reference["catalog"] != result["catalog"]:
        raise ValueError("Order comparison requires identical catalog and adapter fingerprints")
    primary = reference["panels"][config["primary_panel"]]["cases"]
    alternate = result["panels"][config["alternate_panel"]]["cases"]
    report = {}
    for arm in config["arms"]:
        report[arm] = []
        for weight in config["weights"]:
            aligned = pair(primary, alternate, arm, weight)
            for class_margin, review_margin in product(config["class_margins"], config["review_margins"]):
                setting = (0., class_margin, review_margin)
                report[arm].append({"weight": weight, "class_margin": class_margin,
                                    "review_margin": review_margin, **assess(aligned, "combined", setting)})
    write_json(output, {"width": WIDTH, "paired_cases": len(primary), "measurements": report})


if __name__ == "__main__":
    main()
