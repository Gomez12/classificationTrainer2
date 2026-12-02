"""Freeze protected original supplier examples reviewed against the EZ-base catalog."""

import argparse
from collections import Counter
from pathlib import Path
from random import Random

from framework.methodology.state import ROOT, digest, read_json, write_json
from runtime.retrieval import ProductSearch
from teacher_wide_numeric import Catalog, WIDTH, add_reserves
from teacher_wide_retrieval import candidate_policies


def group(path):
    return path.rsplit("/", 1)[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = read_json(parser.parse_args().config)
    for path, checksum in config["inputs"].items():
        if digest(ROOT / path) != checksum:
            raise ValueError(f"Experiment input changed: {path}")
    if config["width"] != WIDTH:
        raise ValueError("Expected exactly 200 choices")
    catalog = Catalog(ROOT / config["catalog"])
    search = ProductSearch(catalog)
    leaves = sorted(catalog.leaves)
    excluded = set(read_json(ROOT / config["excluded"])["family_ids"])
    selected = read_json(ROOT / config["selected"])
    source = read_json(ROOT / config["source"])
    if not source["complete"]:
        raise ValueError("Original export scan is incomplete")
    lookup = {row["id"]: row for row in source["candidates"]}
    seen = set()
    board = []
    for decision in selected["accepted"]:
        row = lookup[decision["id"]]
        expected = decision["path"]
        family = group(expected)
        if expected != row["source_leaf"] or expected not in catalog.leaves or family in excluded or family in seen:
            raise ValueError("A reviewed native reference conflicts with the reserved split")
        seen.add(family)
        language, evidence = row["language"], row["evidence"]
        retrieved = [path for path, _ in search.retrieve(evidence, WIDTH, language)]
        menu = add_reserves(retrieved, leaves, Random(f"{config['seed']}|{row['id']}"))
        case = {key: row[key] for key in ("id", "source", "format", "evidence", "language")}
        case.update(expected=expected, family=family, paths=menu, rationale=decision["evidence_reason"])
        case["paths"] = candidate_policies(case, catalog, search, config["seed"])["protected_fusion"]
        board.append(case)
    if len(seen) < config["minimum_cases"]:
        raise ValueError("Too few independently verified original supplier families")
    output = ROOT / config["output"]
    write_json(output, board)
    write_json(output.with_name(output.stem + "-manifest.json"),
               {"width": WIDTH, "dataset": "Frozen original supplier confirmation",
                "path": output.relative_to(ROOT).as_posix(), "sha256": digest(output),
                "cases": len(board), "families": len(seen), "training_eligible": False,
                "branches": len({row["family"].split("/")[0] for row in board}),
                "languages": Counter(row["language"] for row in board),
                "formats": Counter(row["format"] for row in board),
                "sources": Counter(row["source"] for row in board)})


if __name__ == "__main__":
    main()
