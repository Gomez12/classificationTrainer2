"""Compare matched 200-path retrieval policies on independent development cases."""

import argparse
from collections import Counter
from pathlib import Path
from random import Random
from time import perf_counter

from framework.methodology.state import ROOT, digest, read_json, write_json
from runtime.retrieval import ProductSearch
from teacher_wide_numeric import Catalog, WIDTH, add_reserves

TITLE = {"articlename", "article name", "name", "title", "productname", "productnaam"}
DESCRIPTION = {"description", "omschrijving", "beschreibung", "désignation"}


def views(row):
    title, desc = [], []
    for field in row["evidence"].split(" | "):
        key, sep, text = field.partition(": ")
        if sep and key.casefold() in TITLE:
            title.append(text)
        elif not sep or key.casefold() in DESCRIPTION:
            desc.append(text if sep else field)
    return row.get("title") or " ".join(title), " ".join(desc)


def candidate_policies(row, catalog, search, seed):
    full = row["evidence"]
    language = row["language"]
    title, detail = views(row)
    baseline = row["paths"]
    alternative = [path for path, _ in catalog.retrieve(full[:720], 260, fuzzy=True)]
    rankings = [(1.0, baseline), (0.85, alternative)]
    if title and title != full:
        rankings.append((0.95, [path for path, _ in search.retrieve(title[:240], 160, language)]))
    if detail and detail != full:
        rankings.append((0.75, [path for path, _ in search.retrieve(detail[:520], 170, language)]))
    scores = Counter()
    for weight, paths in rankings:
        for index, path in enumerate(paths, 1):
            scores[path] += weight / (45 + index)
    ordered = sorted(scores, key=lambda path: (-scores[path], path))
    protected = list(dict.fromkeys(baseline[:80] + ordered))
    families = {path.rsplit("/", 1)[0] for path in baseline[:80]}
    diverse = list(baseline[:80])
    for path in ordered:
        family = path.rsplit("/", 1)[0]
        if family not in families:
            families.add(family)
            diverse.append(path)
    reserves = sorted(catalog.leaves)
    return {"lexical": baseline,
            "protected_fusion": add_reserves(protected, reserves, Random(f"{seed}|{row['id']}")),
            "family_diverse": add_reserves(diverse + protected, reserves, Random(f"{seed}|{row['id']}"))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = read_json(parser.parse_args().config)
    for path, checksum in config["inputs"].items():
        if digest(ROOT / path) != checksum:
            raise ValueError(f"Experiment input changed: {path}")
    if config["width"] != WIDTH:
        raise ValueError("The retrieval comparison must use exactly 200 candidates")
    begun = perf_counter()
    catalog = Catalog(ROOT / config["catalog"])
    search = ProductSearch(catalog)
    output = ROOT / config["output"]
    panels, counts = {}, 0
    for name, rel in config["panels"].items():
        boards = {method: [] for method in ("lexical", "protected_fusion", "family_diverse")}
        measures = {method: Counter() for method in boards}
        sample = read_json(ROOT / rel)
        for case in sample:
            expected = case["expected"]
            menus = candidate_policies(case, catalog, search, config["seed"])
            for method, menu in menus.items():
                boards[method].append({**case, "paths": menu})
                if expected:
                    measures[method].update(eligible=1, exact_offered=expected in menu,
                                            top_20=expected in menu[:20],
                                            exact_gains=expected in menu and expected not in menus["lexical"],
                                            exact_losses=expected in menus["lexical"] and expected not in menu)
            counts += 1
        folders = {}
        for method, rows in boards.items():
            path = output.parent / f"{output.stem}-{name.replace(' ','-')}-{method}.json"
            # Some existing development cases contain private original source rows.
            write_json(path, rows)
            folders[method] = {"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)}
        panels[name] = {"metrics": measures, "artifacts": folders}
    seconds = perf_counter() - begun
    write_json(output, {"width": WIDTH, "panels": panels, "paired_cases": counts,
                        "paired_cases_per_minute": 60 * counts / seconds, "seconds": seconds})


if __name__ == "__main__":
    main()
