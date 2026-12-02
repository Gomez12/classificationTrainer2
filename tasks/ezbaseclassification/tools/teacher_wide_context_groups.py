"""Build hierarchy-dependent training examples and genuinely incomplete variant controls."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from random import Random

from breadth_datasets import folding, make_review
from framework.methodology.state import ROOT, digest, read_json, write_json
from runtime.retrieval import ProductSearch
from teacher_wide_breadth_dataset import LANGUAGES, balanced, describe, priority
from teacher_wide_numeric import Catalog, WIDTH, add_reserves, menu_rank, panel_rows

LABELS = {
    "nl-NL": ("Artikel", "Uitvoering", "Productsoort", "Toepassingsgebied"),
    "de": ("Artikel", "Ausführung", "Produktart", "Einsatzgebiet"),
    "en": ("Supplied item", "Variant", "Product type", "Application"),
    "fr": ("Article fourni", "Variante", "Type de produit", "Domaine d'emploi"),
}


def group(path):
    return path.rsplit("/", 1)[0]


def folded_path(catalog, leaf, locale):
    return tuple(map(folding, catalog.labels(leaf, locale)))


def context_evidence(catalog, leaf, locale, split_variant):
    _, section, family, caption = catalog.labels(leaf, locale)
    name, feature, product_type, context = LABELS[locale]
    if split_variant:
        head, _, qualifier = caption.partition(", ")
        return f"{name}: {head} | {feature}: {qualifier} | {product_type}: {family}"
    return f"{name}: {caption} | {product_type}: {family} | {context}: {section}"


def make_options(row, required, search, reserves, seed):
    rng = Random(f"{seed}|{row['id']}")
    retrieved = menu_rank(search, row["evidence"], row["language"], set(reserves), set(required))
    paths = add_reserves(retrieved, [path for path in reserves if path not in required], rng)
    paths = paths[:WIDTH - len(required)]
    for path in required:
        paths.insert(rng.randrange(len(paths) + 1), path)
    if len(paths) != WIDTH or len(paths) != len(set(paths)):
        raise ValueError("Training menu must contain 200 distinct options")
    return paths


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
    guard = read_json(ROOT / config["exclusions"])
    protected = set(guard["family_ids"])
    protected.update(group(row["expected"]) for name in config["protected_tsv"]
                     for row in panel_rows(ROOT / name) if row["expected"])
    protected.update(row["family"] for name in config["protected_json"] for row in read_json(ROOT / name))
    blocked = set(guard["blocked_leaves"])
    reserves = sorted(leaf for leaf in catalog.leaves if leaf not in blocked and group(leaf) not in protected)

    old_rows = [row for name in config["training"] for row in read_json(ROOT / name)]
    old_families = {row["family"] for row in old_rows}
    old_paths = {row["source_leaf"] for row in old_rows}
    choices = defaultdict(list)
    for leaf in reserves:
        choices[group(leaf)].append(leaf)
    captions, hierarchy = defaultdict(list), Counter()
    for leaf in catalog.leaves:
        for locale in LANGUAGES:
            parts = folded_path(catalog, leaf, locale)
            hierarchy[locale, parts] += 1
            if leaf in blocked or group(leaf) in protected:
                continue
            captions[locale, parts[-1]].append(leaf)

    search, seed = ProductSearch(catalog), config["seed"]
    rows, counts, languages = [], Counter(), Counter()

    def record(family, leaf, locale, evidence, required, category, review=False):
        row = {"id": f"context-{category}-{len(rows) + 1:04d}", "family": family,
               "source_leaf": leaf, "language": locale, "evidence": evidence,
               "origin": "synthetic", "format": "supplier-shaped evidence", "source": category}
        paths = make_options(row, required, search, reserves, seed)
        rows.append({**row, "paths": paths, "target": 0 if review else paths.index(leaf) + 1})
        counts[category] += 1
        languages[locale] += 1

    for family in balanced(set(choices) - old_families, seed):
        if counts["hierarchy"] >= config["max_hierarchy"]:
            break
        for locale in sorted(LANGUAGES, key=languages.__getitem__):
            for leaf in sorted(choices[family], key=lambda path: priority(seed, path)):
                parts = folded_path(catalog, leaf, locale)
                similar = [path for path in captions[locale, parts[-1]] if group(path) != family]
                if hierarchy[locale, parts] == 1 and similar:
                    record(family, leaf, locale, context_evidence(catalog, leaf, locale, False),
                           [leaf, *similar[:3]], "hierarchy")
                    break
            else:
                continue
            break

    selected = {row["family"] for row in rows}
    for family in balanced(old_families.intersection(choices), seed ^ 37):
        if counts["qualifier"] >= config["max_qualifier"]:
            break
        for locale in sorted(LANGUAGES, key=languages.__getitem__):
            for leaf in sorted(choices[family], key=lambda path: priority(seed, path)):
                if leaf in old_paths or ", " not in catalog.nodes[leaf][locale]:
                    continue
                head, _, qualifier = catalog.nodes[leaf][locale].partition(", ")
                parts = folded_path(catalog, leaf, locale)
                similar = [path for path in choices[family] if path != leaf and
                           folding(catalog.nodes[path][locale].partition(", ")[0]) == folding(head)]
                if qualifier and similar and hierarchy[locale, parts] == 1:
                    record(family, leaf, locale, context_evidence(catalog, leaf, locale, True),
                           [leaf, *similar[:3]], "qualifier")
                    selected.add(family)
                    break
            else:
                continue
            break

    for family in balanced(old_families.intersection(choices) - selected, seed ^ 73):
        if counts["unselected_variant"] >= config["max_review"]:
            break
        locale = min(LANGUAGES, key=languages.__getitem__)
        leaves = [leaf for leaf in choices[family] if hierarchy[locale, folded_path(catalog, leaf, locale)] == 1]
        if len(leaves) < 2:
            continue
        left, right = leaves[:2]
        fixture = make_review(catalog, family, (left, right), locale, 0, len(rows))["input"]
        evidence = " | ".join([fixture["name"], fixture["description"],
                               *(f"{key}: {value}" for key, value in fixture["attributes"].items())])
        record(family, left, locale, evidence, [left, right], "unselected_variant", review=True)

    exact_rows = [row for row in rows if row["target"]]
    controls = [row for row in rows if not row["target"]]
    for index, row in enumerate(controls, 1):
        exact_rows.insert(min(index * 11, len(exact_rows)), row)
    if len({row["family"] for row in exact_rows}) != len(exact_rows):
        raise ValueError("Training examples repeat catalog families")
    output = ROOT / config["output"]
    write_json(output, exact_rows)
    write_json(output.with_name(output.stem + "-manifest.json"),
               {"width": WIDTH, "branch_coverage": describe(exact_rows), "groups": counts,
                "new_targets": sum(row["family"] not in old_families for row in exact_rows),
                "sha256": digest(output)})


if __name__ == "__main__":
    main()
