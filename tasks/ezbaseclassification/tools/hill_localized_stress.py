"""Render protected catalog examples in underrepresented locales and observed formats."""

import argparse
from collections import Counter, defaultdict
from itertools import cycle
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import monotonic

from breadth_datasets import folding, make_exact, make_review, order
from breadth_retrieval import WeightedIndex, normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from golden_scale import parse_batch
from hill_model import assert_inputs
from hill_multiview_menus import candidate_menus, record_measure
from hill_panels import menu_views
from teacher import CATALOG, FOLDER, RELEASE, SOURCE_TASK, update_current


FORMATS = ("supplier-zip-tsv", "webshop-zip-xml", "legacy-xml")
VARIANTS = (2, 5, 8, 10)


def fixtures(source, config, catalog):
    exact = sorted((row for row in source if row["expected"]), key=lambda row: order(config["seed"], row["id"]))
    review = sorted((row for row in source if not row["expected"]), key=lambda row: order(config["seed"], row["id"]))
    families = defaultdict(list)
    for leaf in catalog.leaves:
        families[leaf.rpartition("/")[0]].append(leaf)
    layouts = cycle(FORMATS)
    cases = []
    for language in config["locales"]:
        for _ in range(config["exact_per_locale"]):
            row = exact.pop()
            leaf = row["expected"]
            siblings = [peer for peer in families[row["group"]] if peer != leaf
                        and folding(catalog.nodes[peer][language]) != folding(catalog.nodes[leaf][language])]
            neighbor = min(siblings, key=lambda peer: order(config["seed"], peer), default=None)
            i = len(cases)
            fixture = make_exact(catalog, leaf, language, VARIANTS[i % len(VARIANTS)], i, neighbor)
            cases.append(fixture)
        for _ in range(config["review_per_locale"]):
            index = next(i for i, row in enumerate(review)
                         if len({folding(catalog.nodes[path][language]) for path in row["possible_leaves"]}) == 2)
            row = review.pop(index)
            cases.append(make_review(catalog, row["group"], row["possible_leaves"], language, 0, len(cases)))
    for i, case in enumerate(cases, 1):
        case.update(id=f"localized-stress-{i:03}", format=next(layouts),
                    source=f"localized synthetic {case['language']}", layout="protected supplier format fixture",
                    scope_evidence="official catalog wording in underrepresented locale")
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    started = monotonic()
    sys.path.insert(0, str(RELEASE))
    sys.path.append(str(SOURCE_TASK / "tools"))
    from runtime.catalog import Catalog, terms
    from runtime.retrieval import ProductSearch, evidence_terms
    from runtime.role_retrieval import RoleRetrieval, product_fields
    from runtime.supplier_input import iter_file_products

    catalog = Catalog(CATALOG)
    source = list(normalized_rows(config["source"]))
    protected = set(read_json(ROOT / config["fit_guard"])["family_ids"])
    if any(row["group"] not in protected for row in source):
        raise ValueError("The localization panel contains a fit-eligible family")
    raw = fixtures(source, config, catalog)
    lost = Counter()
    with TemporaryDirectory(dir=FOLDER) as path:
        inputs = [parsed for _, parsed in parse_batch(raw, catalog, iter_file_products, Path(path), lost)]
    if lost or len(inputs) != len(raw) or len({row["group"] for row in inputs}) != len(inputs):
        raise ValueError(f"Localized fixtures lost category evidence or unique families: {dict(lost)}")
    lexical = ProductSearch(catalog)
    roles = RoleRetrieval(catalog, lexical, "role_chars")
    original = WeightedIndex(catalog, terms)
    menus = []
    metrics = defaultdict(Counter)
    for row in inputs:
        refs = menu_views(original, row, terms, evidence_terms)
        policies = candidate_menus(row, refs, lexical, roles, product_fields)
        choices = {key: policies[key] for key in ("reference_eight", "fused_eight")}
        for key, menu in choices.items():
            if len(set(menu)) != len(menu) or any(path not in catalog.nodes or path.count("/") != 3 for path in menu):
                raise ValueError("The localized fixture offered an invalid category")
            record_measure(metrics[key], menu, choices["reference_eight"], row["expected"])
        menus.append({"id": row["id"], "menus": choices})
    names = config["id"]
    report = {"raw": persist(FOLDER / f"{names}-raw.jsonl.gz", raw),
              "panel": persist(FOLDER / f"{names}-evidence.jsonl.gz", inputs),
              "menus": persist(FOLDER / f"{names}-menus.jsonl.gz", menus), "records": len(inputs),
              "exact": sum(bool(row["expected"]) for row in inputs),
              "review": sum(not row["expected"] for row in inputs),
              "fixture_locales": Counter(row["fixture_language"] for row in inputs),
              "observed_locales": Counter(row["language"] for row in inputs),
              "formats": Counter(row["format"] for row in inputs), "metrics": metrics, "seconds": monotonic() - started}
    output = FOLDER / f"{names}.json"
    write_json(output, report)
    update_current(phase=f"Round-tripped {len(inputs)} localized stress fixtures on protected families",
                   breadth_datasets={"localized stress records": len(inputs), "languages represented": len(config["locales"])},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
