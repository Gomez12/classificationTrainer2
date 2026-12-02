"""Build held-out numeric menus where an identical leaf caption needs product context."""

import argparse
from collections import Counter, defaultdict, deque
from itertools import combinations
from pathlib import Path
from random import Random
from time import perf_counter

from breadth_datasets import folding
from framework.methodology.state import ROOT, digest, read_json, write_json
from runtime.retrieval import ProductSearch
from teacher_wide_breadth_dataset import LANGUAGES, priority
from teacher_wide_context_groups import LABELS
from teacher_wide_numeric import Catalog, WIDTH, add_reserves, menu_rank


def family(leaf):
    return leaf.rsplit("/", 1)[0]


def select(catalog, paths, used_families, used_captions, seed, limit):
    buckets = defaultdict(list)
    context = {}
    for leaf in sorted(catalog.leaves):
        for language in LANGUAGES:
            caption = folding(catalog.nodes[leaf].get(language) or "")
            if caption and len(caption) >= 4:
                buckets[language, caption].append(leaf)
                labels = catalog.labels(leaf, language)
                context[language, leaf] = tuple(" / ".join(filter(None, labels[3 - size:3]))
                                                 for size in range(1, 4))
    candidates = defaultdict(list)
    for (language, _), leaves in buckets.items():
        eligible = [leaf for leaf in leaves if leaf in paths]
        if len(eligible) < 2:
            continue
        frequencies = Counter((size, folding(value)) for leaf in leaves
                              for size, value in enumerate(context[language, leaf]))
        for left, right in combinations(eligible, 2):
            if family(left) == family(right):
                continue
            # Use the nearest distinguishing parent the source can state explicitly.
            for size, (one, other) in enumerate(zip(context[language, left], context[language, right], strict=True)):
                if all(len(folding(value)) > 3 and frequencies[size, folding(value)] == 1
                       for value in (one, other)):
                    candidates[language].append((left, right, one, other))
                    break
    queues = {language: deque(sorted(items, key=lambda item: priority(seed, "|".join(item[:2]))))
              for language, items in candidates.items()}
    result = []
    while len(result) < limit and any(queues.values()):
        for language in LANGUAGES:
            bucket = queues.get(language)
            while bucket:
                left, right, one, other = bucket.popleft()
                families = {family(left), family(right)}
                signatures = {(locale, folding(value)) for leaf in (left, right)
                              for locale, value in catalog.nodes[leaf].items() if value}
                if families & used_families or signatures & used_captions:
                    continue
                used_families.update(families)
                used_captions.update(signatures)
                result.append((language, left, right, one, other))
                break
            if len(result) == limit:
                break
    if len(result) != limit:
        raise ValueError(f"Only {len(result)} independent context contrasts support the requested {limit}")
    return result


def pair_rows(catalog, search, selection, allowed, seed, split, training):
    rows = []
    reserves = sorted(allowed)
    for index, (language, left, right, context_left, context_right) in enumerate(selection, 1):
        group = f"context-{split}-{index:03d}"
        key, _, group_key, _ = LABELS[language]
        caption = catalog.nodes[left][language]
        plain = f"{key}: {caption}"
        rng = Random(f"{seed}|{group}")
        initial = menu_rank(search, plain, language, allowed, {left, right})
        menu = add_reserves(initial[:WIDTH - 2], [path for path in reserves if path not in (left, right)], rng)[:WIDTH - 2]
        for path in (left, right):
            menu.insert(rng.randrange(min(len(menu), 45)), path)
        if len(menu) != WIDTH or len(set(menu)) != WIDTH:
            raise ValueError("A controlled context contrast lost its catalog options")
        for ordinal, (leaf, context, other) in enumerate(((left, context_left, right), (right, context_right, left),
                                                           (left, "", right)), 1):
            text = f"{plain} | {group_key}: {context}" if context else plain
            row = {"id": f"{group}-{ordinal}", "context_group": group, "family": family(leaf), "language": language,
                   "title": caption, "evidence": text, "paths": menu, "format": "separate catalogue context field"}
            if training:
                row.update(source_leaf=leaf, target=menu.index(leaf) + 1 if context else 0,
                           hard_negative=menu.index(other) + 1 if context else 0,
                           origin="synthetic", source="same caption in different catalog contexts")
            else:
                row["expected"] = leaf if context else ""
            rows.append(row)
    return rows


def native_replay(catalog, search, config, allowed, seed):
    chosen = read_json(ROOT / config["native_review"])
    found = read_json(ROOT / config["native_scan"])["candidates"]
    by_id = {row["id"]: row for row in found}
    results = []
    reserves = sorted(allowed)
    for item in chosen["accepted"]:
        row = by_id[item["id"]]
        leaf = row["source_leaf"]
        if leaf not in allowed:
            raise ValueError("A reviewed native group is outside the permitted training split")
        rng = Random(f"{seed}|{row['id']}")
        menu = menu_rank(search, row["evidence"], row["language"], allowed, {leaf})[:WIDTH - 1]
        menu = add_reserves(menu, [path for path in reserves if path != leaf], rng)[:WIDTH - 1]
        position = rng.randrange(25)
        menu.insert(position, leaf)
        results.append({**row, "paths": menu, "target": position + 1, "origin": "supplier",
                        "proof": item["rationale"]})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = read_json(parser.parse_args().config)
    for file, checksum in config["inputs"].items():
        if digest(ROOT / file) != checksum:
            raise ValueError(f"Input changed: {file}")
    started = perf_counter()
    catalog = Catalog(ROOT / config["catalog"])
    leaves = set(catalog.leaves)
    search = ProductSearch(catalog)
    guarded = read_json(ROOT / config["guard"])
    protected = set(guarded["family_ids"])
    evaluated = set()
    for panel in config["previous_panels"]:
        evaluated.update(family(row["expected"]) for row in read_json(ROOT / panel) if row["expected"])
    exposed = set()
    for source in config["previous_training"]:
        for row in read_json(ROOT / source):
            exposed.update(family(leaf) for leaf in [row["source_leaf"], *row["paths"]])
    allowed = {leaf for leaf in leaves - set(guarded["blocked_leaves"]) if family(leaf) not in protected | evaluated}
    held = {leaf for leaf in leaves if family(leaf) in protected - evaluated - exposed}
    rng = Random(config["seed"])
    native = native_replay(catalog, search, config, allowed, config["seed"])
    busy, captions = {row["family"] for row in native}, set()
    train = select(catalog, allowed, busy, captions, config["seed"], config["train_pairs"])
    test = select(catalog, held, busy, captions, config["seed"] ^ 1291,
                  config["development_pairs"] + config["confirmation_pairs"])
    dev_count = config["development_pairs"]
    panels = {
        "training": pair_rows(catalog, search, train, allowed, config["seed"], "training", True),
        "development": pair_rows(catalog, search, test[:dev_count], leaves, config["seed"], "development", False),
        "confirmation": pair_rows(catalog, search, test[dev_count:], leaves, config["seed"], "confirmation", False),
    }
    replay = [row for row in read_json(ROOT / config["replay"]) if row["family"] not in busy
              and all(leaf in allowed for leaf in row["paths"])]
    by_family = {}
    for row in rng.sample(replay, len(replay)):
        by_family.setdefault(row["family"], row)
    random_order = list(by_family.values())
    replay = [row for row in random_order if row["origin"] == "supplier"][:config["supplier_replay"]]
    replay.extend(row for row in [item for item in random_order if not item["target"] and
                                  item["origin"] != "supplier"][:config["control_replay"]])
    replay.extend(row for row in [item for item in random_order if item["target"] and
                                  item["origin"] != "supplier"][:config["synthetic_replay"]])
    mixed = []
    groups = [deque(pool) for pool in (panels["training"], native, replay)]
    while any(groups):
        for pool in groups:
            if pool:
                mixed.append(pool.popleft())
    panels["training"] = mixed
    train_families = {family(leaf) for row in mixed for leaf in [row["source_leaf"], *row["paths"]]}
    for split in ("development", "confirmation"):
        if not train_families.isdisjoint(row["family"] for row in panels[split]):
            raise ValueError("A protected context contrast entered training")
    output = ROOT / config["directory"]
    receipt = {}
    for split, rows in panels.items():
        destination = output / f"{split}.json"
        write_json(destination, rows)
        receipt[split] = {"records": len(rows), "families": len({row["family"] for row in rows}),
                          "contrast_groups": len({row["context_group"] for row in rows if "context_group" in row}),
                          "languages": Counter(row["language"] for row in rows),
                          "sha256": digest(destination)}
    write_json(output / "results.json", {"splits": receipt, "native_new": len(native),
        "seconds": perf_counter() - started,
        "scope": "Each contrast group shares the same caption and menu across two contrasting parent contexts and one unspecified control."})


if __name__ == "__main__":
    main()
