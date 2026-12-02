"""Build independent training groups with catalog facts in distinct source fields."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from random import Random
from time import perf_counter

from framework.methodology.state import ROOT, digest, read_json, write_json
from runtime.catalog import terms
from runtime.retrieval import ProductSearch
from teacher_five_guard import training_exclusions
from teacher_wide_breadth_dataset import balanced, make_menu, priority, unique_paths
from teacher_wide_numeric import Catalog, WIDTH


FIELDS = {
    "de": ("Bezeichnung", "Merkmal der bestellten Ausführung", "Warengruppe"),
    "nl-NL": ("Naam", "Uitvoering volgens bestelregel", "Groep"),
    "en": ("Name", "Ordered specification", "Product group"),
    "fr": ("Désignation", "Caractéristique de la version commandée", "Famille produit"),
}
FORMATS = ("BMEcat XML-shaped", "Excel workbook-shaped", "TSV-shaped", "Webshop XML-shaped")


def choose_families(catalog, allowed, protected, config):
    available = defaultdict(list)
    uniqueness = unique_paths(catalog)
    for leaf in allowed:
        family = leaf.rsplit("/", 1)[0]
        if family not in protected:
            available[family].append(leaf)
    rows = []
    for family in balanced(available, config["seed"]):
        ordinal = len(rows)
        if ordinal >= config["maximum_groups"]:
            break
        for index in range(len(FIELDS)):
            locale = tuple(FIELDS)[(ordinal + index) % len(FIELDS)]
            names = sorted(available[family], key=lambda leaf: priority(config["seed"], leaf))
            solid = []
            for leaf in names:
                if leaf not in uniqueness[locale]:
                    continue
                caption = catalog.nodes[leaf][locale]
                head, comma, rest = caption.partition(", ")
                if comma and head and rest and terms(head) and terms(rest):
                    solid.append((leaf, head, rest))
            if solid:
                leaf, head, rest = solid[0]
                break
        else:
            continue
        languages = FIELDS[locale]
        fields = [f"{languages[0]}: {head}",
                  f"{languages[1]}: {rest}",
                  f"{languages[2]}: {catalog.nodes[family][locale]}"]
        if ordinal % 3 == 1:
            fields = fields[1:] + fields[:1]
        elif ordinal % 3 == 2:
            fields = fields[:1] + fields[2:] + fields[1:2]
        rows.append({"id": f"distributed-catalog-{ordinal + 1:04d}", "family": family, "source_leaf": leaf,
            "language": locale, "format": FORMATS[(ordinal // len(FIELDS)) % len(FORMATS)],
            "origin": "distributed_catalog_synthetic", "source": "exact catalog data in separate fields",
            "evidence": " | ".join(fields), "proof": "Both sold-subject and qualifier are literal catalog text."})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = read_json(parser.parse_args().config)
    for name, checksum in config["inputs"].items():
        if digest(ROOT / name) != checksum:
            raise ValueError(f"Input changed: {name}")
    started = perf_counter()
    catalog = Catalog(ROOT / config["catalog"])
    blocked, blocked_paths = training_exclusions(config)
    source = read_json(ROOT / config["prior_training"])
    seen = {row["family"] for row in source}
    allowed = {path for path in catalog.leaves if path not in blocked_paths and path.rsplit("/", 1)[0] not in blocked}
    rows = choose_families(catalog, sorted(allowed), blocked | seen, config)
    if len(rows) < config["minimum_groups"]:
        raise ValueError(f"Only {len(rows)} catalog families carry usable partitioned descriptors")
    search = ProductSearch(catalog)
    reserves = sorted(allowed)
    processed = [make_menu(search, catalog, row, allowed, reserves, index, config["seed"])
                 for index, row in enumerate(rows)]
    rng = Random(config["seed"])
    actual = [row for row in source if row["origin"] == "supplier"]
    templates = [row for row in source if row["origin"] != "supplier"]
    rng.shuffle(actual)
    rng.shuffle(templates)
    mixed = []
    # Serve different kinds of evidence early enough for a bounded fit to see each.
    while processed or actual or templates:
        offset = len(mixed)
        for bucket in (processed, actual, templates, processed):
            if bucket:
                mixed.append(bucket.pop())
        if len(mixed) == offset:
            break
    if len(mixed) != len({row["family"] for row in mixed}):
        raise ValueError("A class family appears more than once in the new curriculum")
    output = ROOT / config["directory"]
    file = output / "training.json"
    write_json(file, mixed)
    extra = [row for row in mixed if row["origin"] == "distributed_catalog_synthetic"]
    write_json(output / "results.json", {"records": len(mixed), "families": len(mixed), "new_families": len(extra),
        "languages_new": Counter(row["language"] for row in extra), "formats_new": Counter(row["format"] for row in extra),
        "origins": Counter(row["origin"] for row in mixed), "branches_new": len({row["family"].split("/")[0] for row in extra}),
        "width": WIDTH, "seconds": perf_counter() - started, "training_sha256": digest(file),
        "scope": "Synthetic text with catalog-derived facts and independent families. The stated source forms describe field layouts."})


if __name__ == "__main__":
    main()
