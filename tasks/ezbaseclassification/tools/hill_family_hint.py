"""Compare supplier family fields as an independent catalog candidate source."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys
from time import monotonic

from breadth_datasets import folding
from breadth_retrieval import normalized_rows, query_weights
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_family_menus import FamilyOptions
from hill_model import assert_inputs, bounded_stop
from hill_multiview_menus import record_measure
from hill_native_retrieval import merge_menu
from teacher import CATALOG, FOLDER, PROGRESS, RELEASE, update_current


FAMILY_FIELDS = {
    "kind", "range", "group", "product group", "product family", "product range",
    "productgroep", "productfamilie", "groep", "gamme", "groupe produit", "famille produit",
    "produktgruppe", "produktreihe", "produktfamilie",
}


def family_hint(evidence):
    hints = {value for part in evidence.split(" | ")
             for key, sep, value in (part.partition(": "),)
             if sep and folding(key) in FAMILY_FIELDS and 1 < len(value) <= 120}
    return next(iter(hints)) if len(hints) == 1 else None


def alternatives(record, menu, search, family_search, words, product_fields):
    evidence, lang = record["evidence"], record["language"]
    hint = family_hint(evidence)
    title, _, details = product_fields(evidence)
    if not hint or not title:
        return None, [], []
    independent = [leaf for leaf, _ in search.retrieve(f"Name: {title} | {hint}", 5, lang) if leaf not in menu][:2]
    query = query_weights(f"Name: {title} | {hint} | {details}", words)
    strict = []
    for family, _ in family_search.lexical.retrieve(hint, 3, lang):
        children = family_search.children_for(family, query, lang)
        if children:
            best = children[0][1]
            if best not in menu:
                strict.append(best)
        if len(strict) >= 2:
            break
    return hint, independent, strict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    stop = bounded_stop(started, config, read_json(PROGRESS), reserve=20)
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog, terms
    from runtime.retrieval import ProductSearch, evidence_terms
    from runtime.role_retrieval import product_fields

    catalog = Catalog(CATALOG)
    known = set(catalog.leaves)
    search = ProductSearch(catalog)
    family_search = FamilyOptions(catalog, terms, evidence_terms, ProductSearch)
    results = {}
    for label, cohort in config["cohorts"].items():
        base = {row["id"]: row["menus"]["fused_eight"] for row in normalized_rows(cohort["menus"])}
        summary = defaultdict(lambda: defaultdict(Counter))
        examples, output_rows = [], []
        for row in normalized_rows(cohort["panel"]):
            if monotonic() >= stop:
                raise TimeoutError("The registered family hint comparison did not finish")
            menu = base[row["id"]]
            hint, options, resolved = alternatives(row, menu, search, family_search, terms, product_fields)
            choices = {"fused_eight": menu, "title_hint_reserve": merge_menu(menu[:7], options[:1], menu),
                       "title_hint_append": merge_menu(menu, options, width=10),
                       "family_hint_append": merge_menu(menu, resolved, width=10),
                       "family_hint_reserve": merge_menu(menu[:7], resolved[:1], menu)}
            expected = row["expected"]
            for name, candidate in choices.items():
                if len(candidate) != len(set(candidate)) or set(candidate) - known:
                    raise ValueError("A supplier family clue produced an invalid catalog option")
                for group in ("all", f"source::{row['source']}", f"format::{row['format']}"):
                    metrics = summary[group][name]
                    record_measure(metrics, candidate, menu, expected)
                    metrics["with_hint"] += bool(hint)
                    metrics["changed"] += candidate != menu
            if expected and len(examples) < 28 and any((expected in v) != (expected in menu) for v in choices.values()):
                examples.append({"id": row["id"], "source": row["source"], "hint": hint, "expected": expected,
                                 "menus": choices})
            output_rows.append({"id": row["id"], "menus": choices, "family_hint": hint})
        if len(base) != len(output_rows) or {row["id"] for row in output_rows} != base.keys():
            raise ValueError("The family hint comparison did not preserve the registered input identities")
        results[label] = {"metrics": summary, "examples": examples,
                          "menus": persist(FOLDER / f"{config['id']}-{label}-menus.jsonl.gz", output_rows)}
    output = FOLDER / f"{config['id']}.json"
    write_json(output, {"cohorts": results, "seconds": monotonic() - started})
    update_current(phase="Compared exact and family recall using independent supplier grouping clues",
                   hill_metrics={label: data["metrics"]["all"]["fused_eight"]["records"] for label, data in results.items()},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
