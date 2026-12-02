"""Build family-disjoint broad 200-choice training boards for EZ-base."""

import argparse
from collections import Counter, defaultdict, deque
from hashlib import sha256
from pathlib import Path
from random import Random
from time import perf_counter

from breadth_datasets import folding, make_exact, make_review
from framework.methodology.state import ROOT, digest, read_json, write_json
from runtime.ingest import safe_parse
from runtime.retrieval import ProductSearch
from scale import export_products
from teacher_wide_numeric import Catalog, WIDTH, add_reserves, menu_rank, panel_rows


FORMATS = ("json", "tsv", "xml", "xlsx", "zip")
LANGUAGES = ("nl-NL", "de", "en", "fr")


def priority(seed, key):
    return sha256(f"{seed}|{key}".encode()).digest()


def balanced(families, seed):
    branches = defaultdict(deque)
    for family in sorted(families, key=lambda value: priority(seed, value)):
        branches[family.split("/")[0]].append(family)
    while branches:
        for branch in sorted(branches):
            queue = branches[branch]
            yield queue.popleft()
            if not queue:
                del branches[branch]


def unique_paths(catalog):
    signatures = Counter((locale, folding(label)) for leaf in catalog.leaves
                         for locale, label in catalog.nodes[leaf].items())
    return {locale: {leaf for leaf in catalog.leaves
                     if signatures[locale, folding(catalog.nodes[leaf][locale])] == 1}
            for locale in LANGUAGES}


def physical_panel(catalog, name, families, paths_by_family, unique, count, controls, seed):
    rows = []
    for family in families:
        index = len(rows)
        control = index >= count
        if len(rows) == count + controls:
            break
        language = LANGUAGES[index % len(LANGUAGES)]
        options = [path for path in paths_by_family[family] if path in unique[language]]
        if not options or (control and len(options) < 2):
            continue
        options.sort(key=lambda value: priority(seed, value))
        leaf, sibling = options[0], options[1] if len(options) > 1 else None
        if control:
            sample = make_review(catalog, family, (leaf, sibling), language, index % 12, index)
        else:
            sample = make_exact(catalog, leaf, language, index % 12, index, sibling)
        fields = sample["input"]
        evidence = " | ".join([fields["description"], *(f"{key}: {text}" for key, text in fields["attributes"].items())])
        rows.append({"id": f"{name}-{index + 1:03}", "family": family, "expected": sample["expected"] or "",
                     "language": language, "title": fields["name"], "evidence": evidence,
                     "format": FORMATS[((index % len(LANGUAGES)) + index // len(LANGUAGES)) % len(FORMATS)], "rationale": sample["rationale"]})
    if len(rows) != count + controls:
        raise ValueError(f"Only {len(rows)} of the requested {count + controls} panel groups were available")
    if {row["format"] for row in rows} != set(FORMATS):
        raise ValueError("Each physical format needs representation")
    parsed = export_products(rows, lambda path, suffix: safe_parse(path.read_bytes(), path.name, suffix))
    for row in rows:
        product = parsed[row["id"]]
        if not product.evidence or product.language != row["language"]:
            raise ValueError(f"Physical fixture lost evidence or language: {row['id']}")
        row["evidence"] = product.evidence
    return rows


def synthetic_rows(catalog, allowed, old_families, native_families, unique, config):
    by_family = defaultdict(list)
    for leaf in allowed:
        by_family[leaf.rsplit("/", 1)[0]].append(leaf)
    novel = set(by_family) - old_families - native_families
    rows = []
    for family in balanced(novel, config["seed"]):
        index = len(rows)
        if index >= config["new_synthetic"]:
            break
        locale = LANGUAGES[index % len(LANGUAGES)]
        paths = [path for path in by_family[family] if path in unique[locale]]
        if not paths:
            continue
        paths.sort(key=lambda value: priority(config["seed"], value))
        sibling = paths[1] if len(paths) > 1 else None
        form = make_exact(catalog, paths[0], locale, index % 12, index, sibling)
        fields = form["input"]
        evidence = " | ".join([f"Name: {fields['name']}", f"Description: {fields['description']}",
                              *(f"{key}: {value}" for key, value in fields["attributes"].items())])
        rows.append({"id": f"breadth-catalog-{index:04d}", "family": family, "source_leaf": paths[0],
                     "language": locale, "format": form["format"], "origin": "synthetic",
                     "source": "catalog-shaped supplement", "evidence": evidence})
    return rows


def original_rows(candidate_docs, denied, allowed, used, limit):
    found = defaultdict(list)
    for doc in candidate_docs:
        for row in doc["candidates"]:
            family = row["family"]
            if (family in used or family in denied or row["source_leaf"] not in allowed
                    or len(row["evidence"]) < 72):
                continue
            found[family].append(row)
    chosen, footprints = [], Counter()
    for family in balanced(found, 202612022):
        row = min(found[family], key=lambda item: (
            footprints["language", item["language"]] * 3 + footprints["format", item["format"]] * 2,
            not item["proof"].startswith("current catalog annotation"),
            -min(len(item["evidence"]), 500), item["id"]))
        footprints.update([("language", row["language"]), ("format", row["format"])])
        chosen.append({**row, "origin": "supplier"})
        if len(chosen) >= limit:
            break
    return chosen


def make_menu(search, catalog, row, allowed, reserves, ordinal, seed):
    leaf, language = row["source_leaf"], row["language"]
    expected_caption = folding(catalog.nodes[leaf][language])
    candidates = menu_rank(search, row["evidence"], language, allowed, {leaf})
    candidates = [path for path in candidates[:700] if folding(catalog.nodes[path][language]) != expected_caption]
    rng = Random(f"{seed}|{row['id']}")
    if len(candidates) < WIDTH:
        pool = [path for path in reserves if path != leaf and folding(catalog.nodes[path][language]) != expected_caption]
        candidates = add_reserves(candidates, pool, rng)
    paths = candidates[:WIDTH]
    if row.get("target") == 0 or ordinal % 8 == 7:
        target = 0
    else:
        paths.pop()
        maximum = (12, 35, 90, 200)[ordinal % 4]
        slot = rng.randrange(maximum)
        paths.insert(slot, leaf)
        target = slot + 1
    if len(paths) != WIDTH or len(set(paths)) != WIDTH or not set(paths) <= allowed:
        raise ValueError("Invalid or protected training menu")
    return {**row, "paths": paths, "target": target}


def describe(rows):
    return {"cases": len(rows), "families": len({row["family"] for row in rows}),
            "branches": len({row["family"].split("/")[0] for row in rows}),
            "languages": Counter(row["language"] for row in rows),
            "formats": Counter(row["format"] for row in rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = read_json(parser.parse_args().config)
    for path, expected in config["inputs"].items():
        if digest(ROOT / path) != expected:
            raise ValueError(f"Experiment input changed: {path}")
    if config["width"] != WIDTH:
        raise ValueError("The task uses exactly 200 candidates")
    started = perf_counter()
    catalog = Catalog(ROOT / config["catalog"])
    search = ProductSearch(catalog)
    unique = unique_paths(catalog)
    protected = read_json(ROOT / config["exclusions"])
    excluded = set(protected["family_ids"])
    blocked_leaves = set(protected["blocked_leaves"])
    recent = {row["expected"].rsplit("/", 1)[0] for panel in config["previous_panels"]
              for row in panel_rows(ROOT / panel) if row["expected"]}
    initial_training = read_json(ROOT / config["previous_training"])
    already_targets = {row["family"] for row in initial_training}
    seen_in_menus = {path.rsplit("/", 1)[0] for row in initial_training for path in row["paths"]}
    if config.get("older_training"):
        older = read_json(ROOT / config["older_training"])
        seen_in_menus.update(path.rsplit("/", 1)[0] for row in older for path in [row["source_leaf"], *row["menu"]])
    eligible_eval = excluded - recent - seen_in_menus - already_targets
    candidates = defaultdict(list)
    for leaf in catalog.leaves:
        family = leaf.rsplit("/", 1)[0]
        if family in eligible_eval:
            candidates[family].append(leaf)
    families = list(balanced(candidates, config["seed"]))
    n, c = config["per_panel_positive"], config["per_panel_review"]
    panels = {
        "development": physical_panel(catalog, "breadth-development", families[::2], candidates, unique, n, c, config["seed"]),
        "confirmation": physical_panel(catalog, "breadth-confirmation", families[1::2], candidates, unique, n, c, config["seed"]),
    }
    eval_families = {row["family"] for rows in panels.values() for row in rows}
    if len(eval_families) != 2 * (n + c) or eval_families.intersection(seen_in_menus):
        raise ValueError("Protected group overlap")
    allowed = {leaf for leaf in catalog.leaves if leaf not in blocked_leaves
               and leaf.rsplit("/", 1)[0] not in excluded | recent | eval_families}
    docs = [read_json(ROOT / path) for path in config["native_intake"]]
    native = original_rows(docs, set(config["screened_out_families"]), allowed, already_targets, config["native_limit"])
    generated = synthetic_rows(catalog, sorted(allowed), already_targets, {row["family"] for row in native}, unique, config)
    replay_groups = {row["family"]: row for row in initial_training if row["source_leaf"] in allowed}
    replay = iter([replay_groups[family] for family in balanced(replay_groups, config["seed"] ^ 31)]
                  [:config["replay_limit"]])
    ordered = []
    for i in range(len(generated)):
        if i < len(native):
            ordered.append(native[i])
        ordered.append(generated[i])
        if i % 2 == 0 and (previous := next(replay, None)) is not None:
            ordered.append(previous)
    reserves = sorted(allowed)
    target = ROOT / config["output"]
    target.mkdir(parents=True, exist_ok=True)
    all_paths = sorted(catalog.leaves)
    for label, rows in panels.items():
        for row in rows:
            row["paths"] = add_reserves(menu_rank(search, row["evidence"], row["language"], set(all_paths))[:WIDTH],
                                        all_paths, Random(f"{config['seed']}|{row['id']}"))
        write_json(target / f"{label}.json", rows)
    for index in range(0, len(ordered), config["shard_size"]):
        subset = ordered[index:index + config["shard_size"]]
        output = [make_menu(search, catalog, row, allowed, reserves, index + pos, config["seed"])
                  for pos, row in enumerate(subset)]
        write_json(target / f"training-{index // config['shard_size'] + 1:02d}.json", output)
    summary = {f"training-{index // config['shard_size'] + 1:02d}": describe(ordered[index:index + config["shard_size"]])
               for index in range(0, len(ordered), config["shard_size"])}
    for name, rows in panels.items():
        summary[name] = {**describe(rows), "exact": sum(bool(row["expected"]) for row in rows),
                         "top_200": sum(bool(row["expected"]) and row["expected"] in row["paths"] for row in rows)}
    write_json(target / "manifest.json", {"width": WIDTH, "native_new": len(native), "synthetic_new": len(generated),
               "new_training_families": len({row["family"] for row in (*native, *generated)}),
               "union_training": describe(ordered), "splits": summary, "candidate_width": WIDTH,
               "seconds": perf_counter() - started,
               "artifacts": {file.name: digest(file) for file in sorted(target.glob("*.json")) if file.name != "manifest.json"}})


if __name__ == "__main__":
    main()
