"""Prepare source-grounded alternatives without moving related articles across splits."""

import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path
from random import Random

from framework.methodology.state import ROOT, digest, read_json, write_json
from runtime.retrieval import ProductSearch
from teacher_wide_breadth_dataset import balanced, make_menu
from teacher_wide_numeric import Catalog, WIDTH, panel_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = read_json(parser.parse_args().config)
    for path, checksum in config["inputs"].items():
        if digest(ROOT / path) != checksum:
            raise ValueError(f"Experiment input changed: {path}")
    if config["width"] != WIDTH:
        raise ValueError("Expected 200 paths")

    catalog = Catalog(ROOT / config["catalog"])
    source = read_json(ROOT / config["intake"])
    lookup = {row["id"]: row for row in source["candidates"]}
    protected = read_json(ROOT / config["exclusions"])
    families = set(protected["family_ids"])
    blocked = set(protected["blocked_leaves"])
    families.update(row["expected"].rsplit("/", 1)[0] for p in config["protected_tsv"]
                    for row in panel_rows(ROOT / p) if row["expected"])
    families.update(row["family"] for p in config["protected_json"] for row in read_json(ROOT / p))
    allowed = {leaf for leaf in catalog.leaves if leaf not in blocked and leaf.rsplit("/", 1)[0] not in families}
    reserve = sorted(allowed)
    by_group = defaultdict(list)
    seen = set()
    with (ROOT / config["paraphrases"]).open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            donor = lookup[row["id"]]
            expected, locale = row["path"], row["language"]
            key = (row["id"], locale)
            if (expected != donor["source_leaf"] or expected not in allowed or locale not in catalog.languages
                    or key in seen or not row["title"] or not row["evidence"]):
                raise ValueError(f"A source paraphrase has unsupported provenance or scope: {key}")
            seen.add(key)
            by_group[donor["family"]].append(
                {**donor, "id": f"source-language-{row['id'][:22]}-{locale}", "language": locale,
                 "evidence": f"Name: {row['title']} | Description: {row['evidence']}",
                 "source": "manually authored variant of original supplier evidence", "origin": "supplier_paraphrase"},
            )
    if any(len(choices) > 2 for choices in by_group.values()):
        raise ValueError("More than two related variants offered for training")

    seed = config["seed"]
    rng = Random(seed)
    names = list(balanced(by_group, seed))
    rows = [by_group[key][0] for key in names]
    second = [by_group[key][1] for key in names if len(by_group[key]) == 2]
    rng.shuffle(second)
    for index, row in enumerate(second, 1):
        rows.insert(min(index * 3, len(rows)), row)
    search = ProductSearch(catalog)
    data = [make_menu(search, catalog, row, allowed, reserve, index + index // 7, seed)
            for index, row in enumerate(rows)]
    if any(row["target"] == 0 for row in data):
        raise ValueError("Every supported source variant needs its exact path in the candidate menu")
    output = ROOT / config["output"]
    write_json(output, data)
    write_json(output.with_name(output.stem + "-manifest.json"), {
        "width": WIDTH, "native_families": len(by_group), "supported_examples": len(data),
        "branches": len({family.split("/")[0] for family in by_group}),
        "languages": Counter(row["language"] for row in data), "sha256": digest(output),
    })


if __name__ == "__main__":
    main()
