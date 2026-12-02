"""Freeze disjoint supplier-shaped scope panels with catalog-verified paths."""

import argparse
from collections import Counter
from pathlib import Path
from random import Random

from framework.methodology.state import ROOT, digest, read_json, write_json
from runtime.retrieval import ProductSearch
from teacher_wide_numeric import Catalog, WIDTH, add_reserves, panel_rows
from teacher_wide_retrieval import candidate_policies
from teacher_wide_role_stress import SEPARATELY


def family(path):
    return path.rsplit("/", 1)[0]


def reviewed_families(config):
    blocked = set()
    for name in config["prior_panels"] + config["training"]:
        for row in read_json(ROOT / name):
            if path := row.get("expected") or row.get("source_leaf"):
                blocked.add(family(path))
            if name in config["training"]:
                blocked.update(map(family, row["paths"]))
    return blocked


def make_board(source, search, catalog, leaves, config):
    locale = source["language"]
    evidence = f"Name: {source['title']} | Description: {source['evidence']}"
    if source["source_shape"] == "BMEcat XML":
        evidence = f"Description: {source['title']} | Description: {source['evidence']}"
    lexical = [key for key, _ in search.retrieve(evidence, WIDTH, locale)]
    rng = Random(f"{config['seed']}|{source['id']}")
    row = {**source, "source": source["source_shape"], "format": source["source_shape"], "evidence": evidence,
           "family": family(source["expected"]) if source["expected"] else source["id"],
           "paths": add_reserves(lexical, leaves, rng)}
    row["paths"] = candidate_policies(row, catalog, search, config["seed"])["protected_fusion"]
    return row


def add_exclusion(row, catalog):
    expected = row["expected"]
    if not expected or expected not in row["paths"]:
        return row
    alternative = next((key for key in row["paths"] if key != expected and family(key) == family(expected)), None)
    if alternative is None:
        return row
    locale = row["language"]
    caption = catalog.labels(alternative, locale)[-1]
    return {**row, "evidence": f"{row['evidence']} | {SEPARATELY[locale]}: {caption}",
            "separate_path": alternative}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = read_json(parser.parse_args().config)
    for name, checksum in config["inputs"].items():
        if digest(ROOT / name) != checksum:
            raise ValueError(f"Input changed: {name}")
    catalog = Catalog(ROOT / config["catalog"])
    leaves = sorted(catalog.leaves)
    search = ProductSearch(catalog)
    output = ROOT / config["directory"]
    seen = reviewed_families(config)
    panels = {arm: [] for arm in ("development", "confirmation")}
    for source in panel_rows(ROOT / config["source"]):
        if expected := source["expected"]:
            group = family(expected)
            if expected not in catalog.leaves or group in seen:
                raise ValueError(f"{source['id']}: invalid or previously exposed catalog family {group}")
            seen.add(group)
        panels[source["split"]].append(make_board(source, search, catalog, leaves, config))
    manifest = {}
    for split, rows in panels.items():
        clean = output / f"{split}-clean.json"
        stressed = output / f"{split}-exclusion.json"
        augmented = [add_exclusion(row, catalog) for row in rows]
        write_json(clean, rows)
        write_json(stressed, augmented)
        manifest[split] = {
            "groups": len(rows), "families": sum(bool(row["expected"]) for row in rows),
            "branches": len({row["family"].split("/")[0] for row in rows if row["expected"]}),
            "exclusions": sum("separate_path" in row for row in augmented),
            "languages": Counter(row["language"] for row in rows),
            "formats": Counter(row["format"] for row in rows),
            "artifacts": {file.name: digest(file) for file in (clean, stressed)},
        }
    write_json(output / "manifest.json", {
        "catalog": catalog.version, "width": WIDTH, "panels": manifest,
        "scope": "Authored Golden Synthetic examples with source-inspired fields and held-out catalog families.",
        "source_sha256": config["inputs"][config["source"]],
    })


if __name__ == "__main__":
    main()
