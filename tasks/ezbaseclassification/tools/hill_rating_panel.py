"""Freeze exact and missing-rating evaluation cases from the protected catalog archive."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import re
import sys
from time import monotonic

from breadth_datasets import order
from breadth_retrieval import WeightedIndex, normalized_rows
from catalog_coverage import CatalogPaths, caption_text
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_model import assert_inputs, bounded_stop
from hill_multiview_menus import candidate_menus, record_measure
from hill_native_retrieval import merge_menu
from hill_panels import menu_views
from teacher import CATALOG, FOLDER, PROGRESS, RELEASE, update_current


RATING = re.compile(r"\bskg\s*(\*{1,3})(?!\*)", flags=re.IGNORECASE)


def family(leaf):
    return leaf.rpartition("/")[0]


def ratings(text):
    return {len(match.group(1)) for match in RATING.finditer(text)}


def rating_groups(paths, protected):
    clusters = defaultdict(dict)
    for leaf, translations in paths.paths.items():
        for language, levels in translations.items():
            counts = set().union(*(ratings(label) for label in levels))
            if len(counts) == 1:
                key = language, tuple(RATING.sub("skg", caption_text(label)) for label in levels)
                clusters[key][leaf] = counts.pop()
    return {(language, leaf): members for (language, _), members in clusters.items()
            if len(members) > 1 and len(set(members.values())) == len(members)
            and all(family(leaf) in protected for leaf in members)
            for leaf in members}


def prepare(rows, groups, seed):
    choices = []
    for row in rows:
        locale, leaf = row["fixture_language"], row["expected"]
        if peers := groups.get((locale, leaf)):
            if (set(row["validation_paths"]) == {locale}
                    and ratings(row["evidence"]) == {peers[leaf]}):
                choices.append((row, peers))
    families, seen, controls = Counter(), set(), set()
    for selected, peers in sorted(choices, key=lambda item: order(seed, item[0]["id"])):
        leaf, group = selected["expected"], selected["group"]
        if families[group] >= 2 or leaf in seen:
            continue
        families[group] += 1
        seen.add(leaf)
        row = {**selected, "rating_fixture": "explicit", "rated_choices": sorted(peers),
               "observed_rating": peers[leaf]}
        yield row
        key = tuple(sorted(peers))
        if key in controls:
            continue
        controls.add(key)
        masked = RATING.sub("SKG", row["evidence"])
        if ratings(masked) or masked == row["evidence"]:
            raise ValueError("The ambiguity fixture must omit its otherwise visible rating")
        yield {**row, "id": f"{row['id']}-missing-rating", "evidence": masked, "expected": None,
               "kind": "review_missing_rating", "rating_fixture": "missing", "observed_rating": None,
               "possible_leaves": list(key), "rationale": "The input omits the rating that distinguishes the listed candidates."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    started = monotonic()
    stop = bounded_stop(started, config, read_json(PROGRESS), reserve=20)
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog, terms
    from runtime.retrieval import ProductSearch, evidence_terms
    from runtime.role_retrieval import RoleRetrieval, product_fields

    catalog = Catalog(CATALOG)
    protected = set(read_json(ROOT / config["fit_guard"])["family_ids"])
    matches = rating_groups(CatalogPaths(catalog), protected)
    panel = list(prepare(normalized_rows(config["source"]), matches, config["seed"]))
    if not any(row["expected"] for row in panel):
        raise ValueError("No protected examples preserved a discriminating SKG rating")
    index, lexical = WeightedIndex(catalog, terms), ProductSearch(catalog)
    role = RoleRetrieval(catalog, lexical, "role_chars")
    metrics = defaultdict(Counter)
    examples = []
    menus = []
    for row in panel:
        if monotonic() >= stop:
            raise TimeoutError("The rating panel could not freeze all menus within this run")
        views = candidate_menus(row, menu_views(index, row, terms, evidence_terms), lexical, role, product_fields)
        fused = views["fused_eight"]
        rank = int.from_bytes(order(config["seed"], row["id"])[:2], "big") % 3
        oracle = merge_menu(fused[:rank], row["rated_choices"], fused, width=8)
        if not set(row["rated_choices"]) <= set(oracle):
            raise ValueError("The diagnostic menu lost a protected rating choice")
        methods = {"fused_eight": fused, "diagnostic_matched_choices": oracle}
        for name, menu in methods.items():
            record_measure(metrics[name], menu, fused, row["expected"])
            metrics[name]["all_rating_options"] += set(row["rated_choices"]) <= set(menu)
        if row["expected"] and len(examples) < 8:
            examples.append({key: row[key] for key in ("id", "expected", "observed_rating", "rated_choices",
                                                      "fixture_language")} | {"fused_rank": fused.index(row["expected"])+1
                                                                             if row["expected"] in fused else None})
        menus.append({"id": row["id"], "menus": methods})
    output = FOLDER / f"{config['id']}.json"
    write_json(output, {"records": len(panel), "families": len({row["group"] for row in panel}),
                        "fixture_counts": Counter(row["rating_fixture"] for row in panel),
                        "languages": Counter(row["fixture_language"] for row in panel),
                        "formats": Counter(row["format"] for row in panel), "metrics": metrics, "examples": examples,
                        "panel": persist(FOLDER / f"{config['id']}-evidence.jsonl.gz", panel),
                        "menus": persist(FOLDER / f"{config['id']}-menus.jsonl.gz", menus),
                        "seconds": monotonic() - started})
    update_current(phase=f"Froze {len(panel)} protected SKG rating cases and verified matching candidates",
                   breadth_datasets={"SKG rating challenge cases": len(panel)},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
