"""Prepare one exact example per remaining catalog family."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from breadth_datasets import make_exact
from framework.methodology.state import ROOT, digest, read_json, write_json
from runtime.retrieval import ProductSearch
from teacher_wide_breadth_dataset import LANGUAGES, balanced, describe, make_menu, priority, unique_paths
from teacher_wide_numeric import Catalog, WIDTH, panel_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = read_json(parser.parse_args().config)
    for path, checksum in config["inputs"].items():
        if digest(ROOT / path) != checksum:
            raise ValueError(f"Experiment input changed: {path}")
    if config["width"] != WIDTH:
        raise ValueError("Expected 200 catalog candidates")

    catalog = Catalog(ROOT / config["catalog"])
    protected = read_json(ROOT / config["exclusions"])
    excluded = set(protected["family_ids"])
    excluded.update(row["expected"].rsplit("/", 1)[0] for file in config["protected_tsv"]
                    for row in panel_rows(ROOT / file) if row["expected"])
    excluded.update(row["family"] for file in config["protected_json"] for row in read_json(ROOT / file))
    blocked_leaves = set(protected["blocked_leaves"])
    old = {row["source_leaf"].rsplit("/", 1)[0] for file in config["training"] for row in read_json(ROOT / file)}
    allowed = {leaf for leaf in catalog.leaves if leaf not in blocked_leaves and leaf.rsplit("/", 1)[0] not in excluded}
    source_audit = read_json(ROOT / config["source_audit"])
    source_rows = {row["id"]: row for row in read_json(ROOT / source_audit["source"])["candidates"]}
    supplier = []
    for verified in source_audit["accepted"]:
        row = source_rows[verified["id"]]
        if row["source_leaf"] != verified["path"] or row["source_leaf"] not in allowed:
            raise ValueError(f"Invalid reviewed supplier path: {row['id']}")
        supplier.append({**row, "origin": "supplier"})
    supplier_families = {row["family"] for row in supplier}
    if len(supplier_families) != len(supplier):
        raise ValueError("Reviewed supplier family overlap")

    candidates = defaultdict(list)
    for leaf in allowed:
        family = leaf.rsplit("/", 1)[0]
        if family not in old | supplier_families:
            candidates[family].append(leaf)

    unique = unique_paths(catalog)
    locale_counts = Counter()
    rows = []
    for family in balanced(candidates, config["seed"]):
        if len(rows) >= config["limit"]:
            break
        for locale in sorted(LANGUAGES, key=locale_counts.__getitem__):
            paths = sorted((leaf for leaf in candidates[family] if leaf in unique[locale]),
                           key=lambda leaf: priority(config["seed"], leaf))
            if paths:
                break
        else:
            continue
        ordinal = len(rows)
        sample = make_exact(catalog, paths[0], locale, ordinal % 12, ordinal, paths[1] if len(paths) > 1 else None)
        fields = sample["input"]
        evidence = " | ".join([fields["name"], fields["description"],
                               *(f"{key}: {value}" for key, value in fields["attributes"].items())])
        rows.append({"id": f"remaining-family-{ordinal + 1:04d}", "family": family, "source_leaf": paths[0],
                     "language": locale, "format": sample["format"], "origin": "synthetic",
                     "source": "Catalog-based exact family supplement", "evidence": evidence})
        locale_counts[locale] += 1

    ordered = list(rows)
    for index, row in enumerate(supplier):
        ordered.insert(min(index * 5, len(ordered)), row)
    search, reserves = ProductSearch(catalog), sorted(allowed)
    training = [make_menu(search, catalog, row, allowed, reserves, ordinal + ordinal // 7,
                          config["seed"]) for ordinal, row in enumerate(ordered)]
    if any(row["target"] == 0 or row["family"] in excluded for row in training):
        raise ValueError("A remaining-family exact example has an invalid target")
    output = ROOT / config["output"]
    write_json(output, training)
    write_json(output.with_name(output.stem + "-manifest.json"),
               {"width": WIDTH, "untouched_allowed_families": len(candidates),
                "prepared": describe(training), "sha256": digest(output),
                "new_exact_families": sum(row["family"] not in old for row in training),
                "supplier_groups": len(supplier), "catalog_supplement_groups": len(rows)})


if __name__ == "__main__":
    main()
