"""Construct position-balanced training examples while preserving 200 catalog choices."""

import argparse
from collections import Counter
from pathlib import Path
from random import Random

from framework.methodology.state import ROOT, digest, read_json, write_json
from teacher_wide_numeric import WIDTH


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = read_json(parser.parse_args().config)
    if config["width"] != WIDTH:
        raise ValueError("The position experiment requires exactly 200 candidates")
    for path, checksum in config["inputs"].items():
        if digest(ROOT / path) != checksum:
            raise ValueError(f"Experiment input changed: {path}")
    source = ROOT / config["training"]
    rows = read_json(source)
    native = [row for row in rows if row["origin"] == "supplier"]
    catalog = [row for row in rows if row["origin"] == "synthetic"]
    rng = Random(config["seed"])
    rng.shuffle(native)
    rng.shuffle(catalog)
    plan = []
    for index in range(config["supplier_limit"]):
        if index < len(native):
            plan.append(native[index])
        plan.extend(catalog[3 * index:3 * index + 3])

    counts = Counter()
    for index, row in enumerate(plan):
        source_leaf, options, target = row["source_leaf"], row["paths"], row["target"]
        if len(options) != WIDTH or len(set(options)) != WIDTH:
            raise ValueError("An input menu does not contain 200 distinct choices")
        if not target:
            if source_leaf in options:
                raise ValueError("A review control offers the held-out path")
            counts["review"] += 1
            continue
        if index % 3 != 0:
            quarter = (index // 3 + index % 3) % 4
            destination = quarter * 50 + rng.randrange(50) + 1
            options[target - 1], options[destination - 1] = options[destination - 1], options[target - 1]
            row["target"] = destination
        if options[row["target"] - 1] != source_leaf:
            raise ValueError("The answer changed during candidate reordering")
        counts[str((row["target"] - 1) // 50)] += 1
    output = ROOT / config["output"]
    write_json(output, plan)
    write_json(output.with_name(output.stem + "-manifest.json"),
               {"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output), "width": WIDTH,
                "groups": len(plan), "supplier": sum(row["origin"] == "supplier" for row in plan),
                "answer_quartiles": counts})


if __name__ == "__main__":
    main()
