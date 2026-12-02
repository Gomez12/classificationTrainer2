"""Prepare independent catalog cases across physical formats for transfer checks."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from random import Random
from time import perf_counter

from framework.methodology.state import ROOT, digest, read_json, write_json
from runtime.retrieval import ProductSearch
from teacher_wide_breadth_dataset import balanced, physical_panel, unique_paths
from teacher_wide_numeric import Catalog, WIDTH, add_reserves, menu_rank
from teacher_wide_retrieval import candidate_policies


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = read_json(parser.parse_args().config)
    for filename, checksum in config["inputs"].items():
        if digest(ROOT / filename) != checksum:
            raise ValueError(f"Input changed: {filename}")
    started = perf_counter()
    catalog = Catalog(ROOT / config["catalog"])
    reserved = set(read_json(ROOT / config["exclusions"])["family_ids"])
    seen = {row["family"] for row in read_json(ROOT / config["native_candidates"])["candidates"]}
    families = defaultdict(list)
    for leaf in catalog.leaves:
        family = leaf.rsplit("/", 1)[0]
        if family not in reserved and family not in seen:
            families[family].append(leaf)
    rows = physical_panel(catalog, config["panel_name"], balanced(families, config["seed"]),
                          families, unique_paths(catalog), config["positives"], config["controls"], config["seed"])
    search = ProductSearch(catalog)
    leaves = sorted(catalog.leaves)
    allowed = set(leaves)
    for row in rows:
        room = Random(f"{config['seed']}|{row['id']}")
        retrieved = menu_rank(search, row["evidence"], row["language"], allowed)
        row["paths"] = add_reserves(retrieved[:WIDTH], leaves, room)
        row["paths"] = candidate_policies(row, catalog, search, config["seed"])["protected_fusion"]
    if len(rows) != len({row["family"] for row in rows}):
        raise ValueError("A related family appears more than once")
    board = ROOT / config["output"]
    write_json(board, rows)
    write_json(ROOT / config["receipt"], {
        "scope": "Family-disjoint catalog-grounded Golden Synthetic. Real fixture formats are parsed before comparison.",
        "examples": len(rows), "eligible": sum(bool(row["expected"]) for row in rows),
        "controls": sum(not row["expected"] for row in rows),
        "languages": Counter(row["language"] for row in rows), "formats": Counter(row["format"] for row in rows),
        "branches": len({row["family"].split("/", 1)[0] for row in rows}),
        "offered": sum(row["expected"] in row["paths"] for row in rows if row["expected"]),
        "board": config["output"], "sha256": digest(board), "seconds": perf_counter() - started,
    })


if __name__ == "__main__":
    main()
