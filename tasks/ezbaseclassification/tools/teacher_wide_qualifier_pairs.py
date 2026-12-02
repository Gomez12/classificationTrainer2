"""Build family-disjoint 200-choice product pairs with one changing qualifier."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from random import Random

from breadth_datasets import folding
from framework.methodology.state import ROOT, digest, read_json, write_json
from runtime.retrieval import ProductSearch
from teacher_wide_breadth_dataset import LANGUAGES, balanced, priority, unique_paths
from teacher_wide_context_groups import LABELS
from teacher_wide_numeric import Catalog, WIDTH, add_reserves, menu_rank, panel_rows


def choose_pairs(catalog, leaves, languages, seed, limit):
    matches = defaultdict(list)
    unique = unique_paths(catalog)
    for leaf in leaves:
        family = leaf.rsplit("/", 1)[0]
        for language in languages:
            caption = catalog.nodes[leaf][language]
            head, separator, variant = caption.partition(", ")
            if not separator or leaf not in unique[language] or len(variant.strip()) < 2:
                continue
            matches[family, language, folding(head)].append((leaf, head, variant))
    by_group = defaultdict(list)
    for (family, language, _), paths in matches.items():
        if len({folding(item[2]) for item in paths}) >= 2:
            ordered = sorted(paths, key=lambda value: priority(seed, value[0]))
            by_group[family].append((language, ordered[:2]))
    result = []
    locales = Counter()
    for family in balanced(by_group, seed):
        if len(result) >= limit:
            break
        language, paths = min(by_group[family],
                              key=lambda item: (locales[item[0]], priority(seed, item[1][0][0])))
        result.append((family, language, paths))
        locales[language] += 1
    if len(result) < limit:
        raise ValueError(f"Expected {limit} distinct pairs, found {len(result)}")
    return result


def prepare(search, catalog, pairs, menu_leaves, seed, label, training):
    choices = sorted(menu_leaves)
    result = []
    for ordinal, (family, language, items) in enumerate(pairs, 1):
        first, second = items
        target_paths = [first[0], second[0]]
        group_caption = catalog.nodes[family][language]
        key, qualifier, group, _ = LABELS[language]
        evidence = f"{key}: {first[1]} | {group}: {group_caption}"
        pool = menu_rank(search, evidence, language, menu_leaves, set(target_paths))
        rng = Random(f"{seed}|{label}|{family}")
        menu = add_reserves(pool, [leaf for leaf in choices if leaf not in target_paths], rng)[:WIDTH - 2]
        for leaf in target_paths:
            menu.insert(rng.randrange(1, min(50, len(menu)) + 1), leaf)
        if len(menu) != WIDTH or len(set(menu)) != WIDTH:
            raise ValueError("A controlled contrast lost candidates")
        for index, (leaf, _, variant) in enumerate(items, 1):
            row = {"id": f"{label}-{ordinal:03d}-{index}", "family": family, "language": language,
                   "title": first[1], "evidence": f"{evidence} | {qualifier}: {variant}", "paths": menu}
            if training:
                row.update(source_leaf=leaf, target=menu.index(leaf) + 1, origin="synthetic",
                           format="separate source attributes", source="matched catalogue qualifier pair")
            else:
                row["expected"] = leaf
            result.append(row)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = read_json(parser.parse_args().config)
    for name, checksum in config["inputs"].items():
        if digest(ROOT / name) != checksum:
            raise ValueError(f"Experiment input changed: {name}")
    if config["width"] != WIDTH:
        raise ValueError("This task requires exactly 200 choices")
    catalog = Catalog(ROOT / config["catalog"])
    search = ProductSearch(catalog)
    all_paths = set(catalog.leaves)
    guard = read_json(ROOT / config["exclusions"])
    shared_protected = set(guard["family_ids"])
    named = {row["expected"].rsplit("/", 1)[0] for path in config["protected_tsv"]
             for row in panel_rows(ROOT / path) if row["expected"]}
    held_out_excluded = set(read_json(ROOT / config["holdout_excluded"])["family_ids"]) | named
    previous = {row["family"] for rel in config["previous_json"] for row in read_json(ROOT / rel)}
    held_out_excluded.update(previous)
    allowed = {leaf for leaf in all_paths - set(guard["blocked_leaves"])
               if leaf.rsplit("/", 1)[0] not in shared_protected | named | previous}
    test = {leaf for leaf in all_paths if leaf.rsplit("/", 1)[0] not in held_out_excluded}
    seed = config["seed"]
    training_pairs = choose_pairs(catalog, allowed, LANGUAGES, seed, config["train_pairs"])
    test_pairs = choose_pairs(catalog, test, LANGUAGES, seed ^ 33,
                              config["dev_pairs"] + config["confirmation_pairs"])
    sets = {"training": (training_pairs, allowed, True),
            "development": (test_pairs[:config["dev_pairs"]], all_paths, False),
            "confirmation": (test_pairs[config["dev_pairs"]:], all_paths, False)}
    output = ROOT / config["output"]
    metrics = {}
    for name, (pairs, menu_leaves, training) in sets.items():
        rows = prepare(search, catalog, pairs, menu_leaves, seed, name, training)
        path = output.with_name(f"{output.stem}-{name}.json")
        write_json(path, rows)
        metrics[name] = {"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path),
                         "families": len(pairs), "cases": len(rows),
                         "branches": len({row["family"].split("/")[0] for row in rows}),
                         "languages": Counter(row["language"] for row in rows)}
    write_json(output, {"width": WIDTH, "splits": metrics})


if __name__ == "__main__":
    main()
