"""Prepare same-menu sibling contrasts and family-disjoint evaluation panels."""

import argparse
from collections import Counter
from pathlib import Path
from random import Random
from time import perf_counter

from framework.methodology.state import ROOT, digest, read_json, write_json
from runtime.retrieval import ProductSearch
from teacher_wide_numeric import Catalog, WIDTH
from teacher_wide_qualifier_pairs import choose_pairs, prepare


def family(path):
    return path.rsplit("/", 1)[0]


def restrict_menu(row, choices, reserves, seed, catalog):
    paths = [path for path in row["paths"] if path in choices]
    present = set(paths) | {row["source_leaf"]}
    rng = Random(f"{seed}|replay|{row['id']}")
    locale = row["language"]
    absent_caption = catalog.nodes[row["source_leaf"]][locale]
    while len(paths) < WIDTH:
        path = rng.choice(reserves)
        if path not in present and (row["target"] or catalog.nodes[path][locale] != absent_caption):
            present.add(path)
            paths.append(path)
    target = paths.index(row["source_leaf"]) + 1 if row["target"] else 0
    return {**row, "paths": paths, "target": target}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = read_json(parser.parse_args().config)
    for name, checksum in config["inputs"].items():
        if digest(ROOT / name) != checksum:
            raise ValueError(f"Input changed: {name}")
    started = perf_counter()
    catalog = Catalog(ROOT / config["catalog"])
    search = ProductSearch(catalog)
    labels = set(catalog.leaves)
    reserve = read_json(ROOT / config["guard"])
    guard = set(reserve["family_ids"])
    protected_leaves = set(reserve["blocked_leaves"])
    evaluated = set()
    for name in config["previous_panels"]:
        for row in read_json(ROOT / name):
            if path := row.get("expected"):
                evaluated.add(family(path))
    exposed = set()
    for name in config["previous_training"]:
        for row in read_json(ROOT / name):
            exposed.add(family(row["source_leaf"]))
            exposed.update(map(family, row["paths"]))
    choices = {path for path in labels if family(path) not in guard | evaluated and path not in protected_leaves}
    tests = {path for path in labels if family(path) in guard - evaluated - exposed}
    seed = config["seed"]
    languages = ("de", "en", "fr", "nl-NL")
    training_pairs = choose_pairs(catalog, choices, languages, seed, config["training_pairs"])
    test_pairs = choose_pairs(catalog, tests, languages, seed ^ 8191, config["development_pairs"] + config["confirmation_pairs"])
    training = prepare(search, catalog, training_pairs, choices, seed, "sibling-training", True)
    contrast = set()
    pairs = []
    for first, second in zip(training[::2], training[1::2], strict=True):
        if first["family"] != second["family"] or first["paths"] != second["paths"]:
            raise ValueError("Expected a pair sharing its catalog family and menu")
        first["contrast"], second["contrast"] = second["target"], first["target"]
        contrast.add(first["family"])
        pairs.append((first, second))

    replay = [row for row in read_json(ROOT / config["replay"]) if row["family"] not in contrast
              and row["source_leaf"] in choices]
    rng = Random(seed)
    rng.shuffle(replay)
    original = [row for row in replay if row["origin"] == "supplier"][:config["supplier_replay"]]
    controls = [row for row in replay if row["target"] == 0 and row["origin"] != "supplier"][:config["control_replay"]]
    reserves = sorted(choices)
    original = [restrict_menu(row, choices, reserves, seed, catalog) for row in original]
    controls = [restrict_menu(row, choices, reserves, seed, catalog) for row in controls]
    mixed = []
    for index, pair in enumerate(pairs):
        mixed.extend(pair)
        if index < len(original):
            mixed.append(original[index])
        if index < len(controls):
            mixed.append(controls[index])
    if len(original) < config["supplier_replay"] or len(controls) < config["control_replay"]:
        raise ValueError("Replay does not meet its ordinary-source and review quotas")
    development = prepare(search, catalog, test_pairs[:config["development_pairs"]], labels, seed, "sibling-development", False)
    confirmation = prepare(search, catalog, test_pairs[config["development_pairs"]:], labels, seed, "sibling-confirmation", False)
    for rows in (development, confirmation):
        for row in rows:
            row["format"] = "structured qualifier pair"
        test_families = {row["family"] for row in rows}
        if test_families & {family(path) for row in mixed for path in [row["source_leaf"], *row["paths"]]}:
            raise ValueError("A held-out family entered the training data or distractors")
    output = ROOT / config["directory"]
    manifests = {}
    for key, rows in (("training", mixed), ("development", development), ("confirmation", confirmation)):
        path = output / f"{key}.json"
        write_json(path, rows)
        manifests[key] = {"records": len(rows), "families": len({row["family"] for row in rows}),
                          "languages": Counter(row["language"] for row in rows), "sha256": digest(path)}
    write_json(output / "manifest.json", {"width": WIDTH, "contrast_groups": len(contrast),
        "ordinary_supplier": len(original), "review_controls": len(controls), "panels": manifests,
        "seconds": perf_counter() - started,
        "scope": "Same-menu synthetic product pairs with factual qualifiers; original-source and review replay in training."})


if __name__ == "__main__":
    main()
