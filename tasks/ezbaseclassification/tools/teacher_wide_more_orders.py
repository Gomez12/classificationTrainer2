"""Test additional equivalent candidate orders without widening the shortlist."""

import argparse
from pathlib import Path

from framework.methodology.state import ROOT, digest, read_json, write_json
from teacher_wide_calibration import assess
from teacher_wide_numeric import WIDTH
from teacher_wide_order_stability import pair, rotate


def ensemble(original, other_orders, arm):
    aligned = [pair(original, variants, arm, 1.0) for variants in other_orders]
    result = []
    for reference, *alternates in zip(original, *aligned, strict=True):
        scores = [reference["scores"][arm], *(row["scores"]["combined"] for row in alternates)]
        mean = [sum(values) / len(scores) for values in zip(*scores, strict=True)]
        result.append({**reference, "scores": {"combined": mean}})
    return result


def freeze(config, output):
    rows = read_json(ROOT / config["panel"])
    files = {}
    for label, seed in config["orders"].items():
        alt = rotate(rows, seed)
        path = output.with_name(f"{output.stem}-{label}.json")
        write_json(path, alt)
        files[label] = {"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)}
    write_json(output, {"width": WIDTH, "cases": len(rows), "panels": files})


def measure(config, output):
    original = read_json(ROOT / config["original_scores"])
    second = read_json(ROOT / config["alternate_scores"])
    extra = read_json(ROOT / config["extra_scores"])
    if original["adapters"] != second["adapters"] or original["adapters"] != extra["adapters"]:
        raise ValueError("Every equivalent menu must be scored by identical weights")
    if original["catalog"] != second["catalog"] or original["catalog"] != extra["catalog"]:
        raise ValueError("Every equivalent menu must use the same catalog")
    arm = config["arm"]
    cases = original["panels"][config["main"]]["cases"]
    already = second["panels"][config["main"]]["cases"]
    available = {key: value["cases"] for key, value in extra["panels"].items()}
    routes = {"two": [already], **{label: [already, *(available[key] for key in values)]
                                   for label, values in config["combinations"].items()}}
    outcomes = {}
    for label, alternate in routes.items():
        blended = ensemble(cases, alternate, arm)
        outcomes[label] = [{"class_margin": threshold[0], "review_margin": threshold[1],
                            **assess(blended, "combined", (0.0, *threshold))}
                           for threshold in config["grid"]]
    write_json(output, {"width": WIDTH, "case_count": len(cases), "measurements": outcomes})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = read_json(parser.parse_args().config)
    for path, checksum in config["inputs"].items():
        if digest(ROOT / path) != checksum:
            raise ValueError(f"Experiment input changed: {path}")
    if config["width"] != WIDTH:
        raise ValueError("Expected 200 candidates")
    operation = {"freeze": freeze, "measure": measure}[config["operation"]]
    operation(config, ROOT / config["output"])


if __name__ == "__main__":
    main()
