"""Freeze manually identified German PDF articles as a diagnostic 200-choice board."""

import argparse
from collections import Counter
import csv
from pathlib import Path
from random import Random

from framework.methodology.state import ROOT, digest, read_json, write_json
from runtime.retrieval import ProductSearch
from teacher_wide_numeric import Catalog, WIDTH, add_reserves
from teacher_wide_order_stability import rotate
from teacher_wide_retrieval import candidate_policies


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = read_json(parser.parse_args().config)
    for name, checksum in config["inputs"].items():
        if digest(ROOT / name) != checksum:
            raise ValueError(f"Experiment input changed: {name}")
    if config["width"] != WIDTH:
        raise ValueError("Expected the fixed 200 candidates")

    catalog = Catalog(ROOT / config["catalog"])
    search = ProductSearch(catalog)
    leaves = sorted(catalog.leaves)
    articles = {row["gtin"]: row for row in read_json(ROOT / config["source"])}
    excluded_from_independence = set(read_json(ROOT / config["held_out_scope"])["family_ids"])
    for path in config["exclude_from_independence"]:
        excluded_from_independence.update(row["family"] for row in read_json(ROOT / path))
    board = []
    seen = set()
    with (ROOT / config["reviewed"]).open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            path, gtin = row["expected"], row["gtin"]
            group = path.rsplit("/", 1)[0]
            if path not in catalog.leaves or gtin in seen:
                raise ValueError("Unknown or duplicate verified German PDF article")
            matches = [item for item in articles[gtin]["page_matches"] if item["page"] == int(row["page"])
                       and item["heading_group_on_page"] == row["group_code"]]
            if len(matches) != 1:
                raise ValueError("The stated product group does not match the verified PDF identity")
            seen.add(gtin)
            dimensions = matches[0]["dimensions_and_pack"]
            evidence = f"Name: {row['title']} | Description: {row['evidence']} | Abmessungen / Verpackung: {dimensions}"
            case = {"id": f"german-pdf-{len(board) + 1:02}", "expected": path, "family": group,
                    "language": "de", "title": row["title"], "format": "PDF", "evidence": evidence,
                    "independent_family": group not in excluded_from_independence}
            lexical = [leaf for leaf, _ in search.retrieve(evidence, WIDTH, "de")]
            lexical = add_reserves(lexical, leaves, Random(f"{config['seed']}|{case['id']}"))
            case["paths"] = candidate_policies({**case, "paths": lexical}, catalog, search, config["seed"])["protected_fusion"]
            board.append(case)
    output = ROOT / config["output"]
    final = {}
    for kind, rows in (("original", board), ("rotated", rotate(board, config["rotation_seed"]))):
        path = output.with_name(f"{output.stem}-{kind}.json")
        write_json(path, rows)
        final[kind] = {"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)}
    write_json(output, {"width": WIDTH, "cases": len(board), "families": len({row["family"] for row in board}),
                        "diagnostic_only": True, "training_eligible": False,
                        "cases_by_scope": Counter("unexposed" if row["independent_family"] else "previously_exposed"
                                                   for row in board),
                        "distinct_unexposed_families": len({row["family"] for row in board if row["independent_family"]}),
                        "offered_exact": sum(row["expected"] in row["paths"] for row in board), "panels": final})


if __name__ == "__main__":
    main()
