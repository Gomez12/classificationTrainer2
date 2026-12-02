"""Freeze an authored natural-evidence panel using the current 200-candidate policy."""

import argparse
from collections import Counter
from pathlib import Path
from random import Random

from framework.methodology.state import ROOT, digest, read_json, write_json
from runtime.retrieval import ProductSearch
from teacher_wide_numeric import Catalog, WIDTH, add_reserves, panel_rows
from teacher_wide_retrieval import candidate_policies


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = read_json(parser.parse_args().config)
    for path, checksum in config["inputs"].items():
        if digest(ROOT / path) != checksum:
            raise ValueError(f"Experiment input changed: {path}")
    if config["width"] != WIDTH:
        raise ValueError("Expected 200 choices")
    catalog = Catalog(ROOT / config["catalog"])
    search = ProductSearch(catalog)
    leaves = sorted(catalog.leaves)
    known_leaves = set(leaves)
    protected = set()
    for rel in config["training"]:
        for row in read_json(ROOT / rel):
            protected.add(row["source_leaf"].rsplit("/", 1)[0])
            protected.update(item.rsplit("/", 1)[0] for item in (row.get("paths") or row["menu"]))
    for rel in config["other_panels"]:
        protected.update(row["family"] for row in read_json(ROOT / rel))
    seen = set()
    rows = []
    for case in panel_rows(ROOT / config["source"]):
        if expected := case["expected"]:
            family = expected.rsplit("/", 1)[0]
            if expected not in known_leaves or family in protected or family in seen:
                raise ValueError(f"Unexpected or previously exposed family: {family}")
            seen.add(family)
        else:
            family = case["id"]
        evidence = f"{case['title']} | {case['evidence']}"
        lexical = [path for path, _ in search.retrieve(evidence, WIDTH, case["language"])]
        lexical = add_reserves(lexical, leaves, Random(f"{config['seed']}|{case['id']}"))
        row = {**case, "family": family, "evidence": evidence, "paths": lexical}
        row["paths"] = candidate_policies(row, catalog, search, config["seed"])["protected_fusion"]
        rows.append(row)
    output = ROOT / config["output"]
    write_json(output, rows)
    positive = [row for row in rows if row["expected"]]
    write_json(output.with_name(output.stem + "-manifest.json"),
               {"width": WIDTH, "scope": "Independent synthetic supplier-shaped natural evidence",
                "path": output.relative_to(ROOT).as_posix(), "sha256": digest(output),
                "positive_families": len(positive), "review_controls": len(rows)-len(positive),
                "covered_branches": len({row["family"].split("/")[0] for row in positive}),
                "languages": Counter(row["language"] for row in rows),
                "source_shapes": Counter(row["source_shape"] for row in rows)})


if __name__ == "__main__":
    main()
