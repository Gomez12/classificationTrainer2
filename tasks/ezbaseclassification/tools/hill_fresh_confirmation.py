"""Freeze newly measured families for the Teacher's protected Golden Synthetic comparison."""

import argparse
from collections import Counter, defaultdict
from itertools import chain
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import monotonic

from breadth_datasets import folding, make_exact, make_review, order
from breadth_retrieval import WeightedIndex, normalized_rows
from catalog_coverage import CatalogPaths, LOCALIZED
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from golden_scale import parse_batch
from hill_evaluate import verify_checkpoint, verify_panel_exposure
from hill_model import assert_inputs, bounded_stop, diversity_order
from hill_multiview_menus import candidate_menus, record_measure
from hill_panels import menu_views
from teacher import CATALOG, FOLDER, PROGRESS, RELEASE, SOURCE_TASK, update_current


def measured_families(paths):
    families = set()
    measured = 0
    for path in paths:
        with (ROOT / path).open(encoding="utf-8") as source:
            for line in source:
                pair = json.loads(line)
                reference = pair["base"]
                if reference["id"] != pair["fitted"]["id"]:
                    raise ValueError("A historical comparison contains an unmatched article")
                families.add(reference["group"])
                if expected := reference["expected"]:
                    families.add(expected.rpartition("/")[0])
                measured += 1
    return families, measured


def author(catalog, rows, config):
    paths = CatalogPaths(catalog)
    by_family = defaultdict(list)
    for leaf in catalog.leaves:
        by_family[leaf.rpartition("/")[0]].append(leaf)
    retained = []
    variants = {}
    for row in rows:
        locale, leaf, group = row["fixture_language"], row["expected"], row["group"]
        if not leaf or paths.candidates({locale: paths.paths[leaf][locale]}) != {leaf}:
            continue
        retained.append(row)
        key = (group, locale)
        if key not in variants:
            options = sorted(by_family[group], key=lambda value: order(config["seed"], value))
            variants[key] = {folding(catalog.nodes[option][locale]): option for option in options}
    ambiguous = [row for row in retained if len(variants[row["group"], row["fixture_language"]]) >= 2]
    controls = diversity_order(ambiguous, config["review_target"], config["seed"] + 1)
    control_ids = {row["group"] for row in controls}
    exact = diversity_order(retained, config["exact_target"], config["seed"], excluded=control_ids)
    if len(exact) != config["exact_target"] or len(controls) != config["review_target"]:
        raise ValueError("The independent family inventory cannot support the requested benchmark")
    cases = []
    for ordinal, template in enumerate(chain(exact, controls), 1):
        locale, leaf, group = template["fixture_language"], template["expected"], template["group"]
        alternatives = variants[group, locale]
        if group in control_ids:
            options = tuple(list(alternatives.values())[:2])
            case = make_review(catalog, group, options, locale, ordinal % 12, ordinal)
            provenance = "Unspecified ordered variant in a catalog family"
        else:
            head = folding(catalog.nodes[leaf][locale])
            neighbor = next((other for title, other in alternatives.items() if title != head), None)
            mode = 5 if neighbor and ordinal % 2 else (0, 4, 8)[ordinal % 3]
            case = make_exact(catalog, leaf, locale, mode, ordinal, neighbor)
            assortment = LOCALIZED[locale][1]
            case["input"]["attributes"][assortment] = " / ".join(paths.paths[leaf][locale][:-1])
            case["rationale"] = "The supplied item and local catalog path identify exactly one level-four category."
            provenance = "Single-locale catalog path with supplier field roles"
        cases.append({
            **case, "id": f"fresh-protected-golden-{ordinal:04}",
            "format": template["format"], "source": template["source"],
            "layout": "single-locale supplier field roles", "scope_evidence": provenance,
        })
    return cases, len({row["group"] for row in retained})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    started = monotonic()
    stop = bounded_stop(started, config, read_json(PROGRESS), reserve=30)
    sys.path.insert(0, str(RELEASE))
    sys.path.append(str(SOURCE_TASK / "tools"))
    from runtime.catalog import Catalog, terms
    from runtime.retrieval import ProductSearch, evidence_terms
    from runtime.role_retrieval import RoleRetrieval, product_fields
    from runtime.supplier_input import iter_file_products

    catalog = Catalog(CATALOG)
    guarded = set(read_json(ROOT / config["fit_guard"])["family_ids"])
    excluded, prior_cases = measured_families(config["historical_traces"])
    for manifest in config["excluded_splits"]:
        excluded.update(read_json(ROOT / manifest)["family_ids"])
    allowed = guarded - excluded
    rows = [row for row in normalized_rows(config["pool"]) if row["group"] in allowed]
    cases, eligible_families = author(catalog, rows, config)
    rejected = Counter()
    with TemporaryDirectory(dir=FOLDER, prefix="fresh-confirmation-") as temporary:
        normalized = [row for _, row in parse_batch(cases, catalog, iter_file_products, Path(temporary), rejected)]
    by_id = {row["id"]: row for row in normalized}
    if len(by_id) != len(cases) or rejected:
        raise ValueError(f"The round trip did not retain every evidence cue: {dict(rejected)}")
    for row in normalized:
        if row["expected"]:
            local_evidence = f" {folding(row['evidence'])} "
            parts = row["group"].split("/")
            labels = [catalog.nodes["/".join(parts[:depth])][row["fixture_language"]] for depth in range(1, 4)]
            if any(f" {folding(label)} " not in local_evidence for label in labels):
                raise ValueError(f"An exact case lost its catalog context: {row['id']}")
    for checkpoint in config["checkpoints"]:
        verify_panel_exposure(by_id, verify_checkpoint(checkpoint))

    index, lexical = WeightedIndex(catalog, terms), ProductSearch(catalog)
    roles = RoleRetrieval(catalog, lexical, "role_chars")
    metrics = defaultdict(Counter)
    offers = []
    for case in cases:
        row = by_id[case["id"]]
        if monotonic() >= stop:
            raise TimeoutError("The complete protected menu freeze did not fit this run")
        source = menu_views(index, row, terms, evidence_terms)
        candidates = candidate_menus(row, source, lexical, roles, product_fields)["fused_eight"]
        for group in ("all", row["kind"], row["format"], row["fixture_language"]):
            record_measure(metrics[group], candidates, candidates, row["expected"])
        offers.append({"id": row["id"], "menus": {"fused_eight": candidates}})
    prefix = FOLDER / config["id"]
    report = {
        "exact": config["exact_target"], "controls": config["review_target"],
        "families": len({row["group"] for row in normalized}),
        "eligible_unmeasured_families": eligible_families, "historical_pairs_excluded": prior_cases,
        "catalog_version": catalog.version, "catalog_sha256": digest(CATALOG),
        "training_eligible": False, "split": "protected_confirmation",
        "inputs": persist(prefix.with_name(prefix.name + "-fixtures.jsonl.gz"), cases),
        "panel": persist(prefix.with_name(prefix.name + "-evidence.jsonl.gz"), normalized),
        "menus": persist(prefix.with_name(prefix.name + "-menus.jsonl.gz"), offers),
        "formats": Counter(row["format"] for row in normalized),
        "fixture_languages": Counter(row["fixture_language"] for row in normalized),
        "kinds": Counter(row["kind"] for row in normalized), "metrics": metrics,
        "seconds": monotonic() - started,
    }
    output = prefix.with_suffix(".json")
    write_json(output, report)
    update_current(phase=f"Froze {report['families']} previously unmeasured protected families",
                   breadth_datasets={"new exact product references": report["exact"],
                                     "new ambiguous controls": report["controls"]},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
