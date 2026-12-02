"""Freeze fresh physical evidence with independently stated variant attributes."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from random import Random

from breadth_datasets import make_exact, make_review
from framework.methodology.state import ROOT, digest, read_json, write_json
from runtime.ingest import safe_parse
from runtime.retrieval import ProductSearch
from scale import export_products
from teacher_wide_breadth_dataset import FORMATS, LANGUAGES, balanced, priority, unique_paths
from teacher_wide_numeric import Catalog, WIDTH, add_reserves, menu_rank, panel_rows
from teacher_wide_order_stability import rotate


FIELD_NAMES = {
    "nl-NL": ("Type product", "Uitvoering"),
    "de": ("Produktart", "Ausführung"),
    "en": ("Product type", "Variant"),
    "fr": ("Type de produit", "Variante"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = read_json(parser.parse_args().config)
    for name, checksum in config["inputs"].items():
        if digest(ROOT / name) != checksum:
            raise ValueError(f"Experiment input changed: {name}")
    if config["width"] != WIDTH:
        raise ValueError("Expected the fixed 200 choices")

    catalog = Catalog(ROOT / config["catalog"])
    unavailable = set(read_json(ROOT / config["excluded"])["family_ids"])
    unavailable.update(row["family"] for name in config["seen"] for row in read_json(ROOT / name))
    unavailable.update(row["expected"].rsplit("/", 1)[0] for name in config["previous_tsv"]
                       for row in panel_rows(ROOT / name) if row["expected"])
    choices = defaultdict(list)
    for leaf in catalog.leaves:
        group = leaf.rsplit("/", 1)[0]
        if group not in unavailable:
            choices[group].append(leaf)

    number, controls = config["positive"], config["controls"]
    seed = config["seed"]
    unique = unique_paths(catalog)
    rows = []
    for group in balanced(choices, seed):
        index = len(rows)
        if len(rows) == number + controls:
            break
        control = index >= number
        split = (index + index // len(LANGUAGES)) % 2 == 0 and not control
        locale = LANGUAGES[index % len(LANGUAGES)]
        options = sorted((leaf for leaf in choices[group] if leaf in unique[locale]),
                         key=lambda key: priority(seed, key))
        if split:
            options = [leaf for leaf in options if ", " in catalog.nodes[leaf][locale]]
        if not options or (control and len(options) < 2):
            continue
        leaf = options[0]
        sibling = options[1] if len(options) > 1 else None
        if control:
            fixture = make_review(catalog, group, (leaf, sibling), locale, index % 12, index)
        else:
            fixture = make_exact(catalog, leaf, locale, index % 12, index, sibling)
        product = fixture["input"]
        title, description, attributes = product["name"], product["description"], product["attributes"]
        if split:
            title, _, variant = catalog.nodes[leaf][locale].partition(", ")
            description = catalog.nodes[group][locale]
            type_field, variant_field = FIELD_NAMES[locale]
            attributes = {type_field: description, variant_field: variant}
        evidence = " | ".join([description, *(f"{name}: {value}" for name, value in attributes.items())])
        format_number = (index // len(LANGUAGES) + index % len(LANGUAGES)) % len(FORMATS)
        rows.append({"id": f"fresh-order-{index + 1:03d}", "family": group, "expected": fixture["expected"] or "",
                     "language": locale, "title": title, "evidence": evidence, "format": FORMATS[format_number],
                     "kind": "unselected_variant" if control else "split_attributes" if split else "catalog_caption"})
    if len(rows) != number + controls:
        raise ValueError("There are too few unexposed independent product families")

    parsed = export_products(rows, lambda path, format_name: safe_parse(path.read_bytes(), path.name, format_name))
    catalog_paths = sorted(catalog.leaves)
    search = ProductSearch(catalog)
    for row in rows:
        product = parsed[row["id"]]
        if product.language != row["language"] or not product.evidence:
            raise ValueError("Physical parser changed a product fixture")
        row["evidence"] = product.evidence
        row["paths"] = add_reserves(menu_rank(search, row["evidence"], row["language"], set(catalog_paths))[:WIDTH],
                                     catalog_paths, Random(f"{seed}|{row['id']}"))

    output = ROOT / config["output"]
    files = {}
    for name, board in (("original", rows), ("rotated", rotate(rows, config["rotation_seed"]))):
        path = output.with_name(f"{output.stem}-{name}.json")
        write_json(path, board)
        files[name] = {"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)}
    write_json(output, {"width": WIDTH, "training_eligible": False, "families": len(rows),
                        "branches": len({row["family"].split("/")[0] for row in rows}),
                        "languages": Counter(row["language"] for row in rows),
                        "formats": Counter(row["format"] for row in rows),
                        "kinds": Counter(row["kind"] for row in rows),
                        "offered_exact": sum(row["expected"] in row["paths"] for row in rows), "artifacts": files})


if __name__ == "__main__":
    main()
