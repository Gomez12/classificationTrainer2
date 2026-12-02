"""Freeze matched original and rewritten evidence for unseen product families."""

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


def candidates(row, search, catalog, leaves, seed):
    lexical = [path for path, _ in search.retrieve(row["evidence"], WIDTH, row["language"])]
    lexical = add_reserves(lexical, leaves, Random(f"{seed}|{row['id']}"))
    return candidate_policies({**row, "paths": lexical}, catalog, search, seed)["protected_fusion"]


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
    known = set(leaves)
    source = read_json(ROOT / config["source"])
    lookup = {row["id"]: row for row in source["candidates"]}
    excluded = set(read_json(ROOT / config["excluded"])["family_ids"])
    excluded.update(row["family"] for row in read_json(ROOT / config["previous_confirmation"]))
    original, revised = [], []
    coverage = Counter()
    used = set()
    with (ROOT / config["wording"]).open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            donor = lookup[row["id"]]
            family, expected = donor["family"], row["expected"]
            if (family in excluded or family in used or expected not in known
                    or expected != donor["source_leaf"] or row["language"] not in catalog.languages):
                raise ValueError(f"Unverified or exposed product family: {family}")
            used.add(family)
            reference = {key: donor[key] for key in ("id", "family", "format", "evidence", "language")}
            reference["expected"] = expected
            reference["paths"] = candidates(reference, search, catalog, leaves, config["seed"])
            changed = {**reference, "language": row["language"], "title": row["title"], "evidence": row["evidence"]}
            # Reuse the original candidate paths to isolate evidence wording and translation.
            coverage.update(original=expected in reference["paths"],
                            natural_retrieval=expected in candidates(changed, search, catalog, leaves, config["seed"]),
                            translated=changed["language"] != reference["language"])
            original.append(reference)
            revised.append(changed)
    if len(used) < config["minimum_groups"]:
        raise ValueError("Too few independent verified product groups")

    output = ROOT / config["output"]
    artifacts = {}
    for label, rows in (("original", original), ("wording", revised)):
        for order, board in (("original_order", rows), ("rotated_order", rotate(rows, config["seed"]))):
            label_key = f"{label}_{order}"
            path = output.with_name(f"{output.stem}-{label_key}.json")
            write_json(path, board)
            artifacts[label_key] = {"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)}
    write_json(output, {"width": WIDTH, "families": len(used),
                        "branches": len({group.split("/")[0] for group in used}),
                        "training_eligible": False, "articles": len(original),
                        "languages_original": Counter(row["language"] for row in original),
                        "languages_wording": Counter(row["language"] for row in revised),
                        "formats": Counter(row["format"] for row in original), "retrieval_diagnostic": coverage,
                        "artifacts": artifacts})


if __name__ == "__main__":
    main()
