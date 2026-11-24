"""Freeze a larger family-held-out quality benchmark with explicit scope strata."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import monotonic

from breadth_datasets import folding, make_review, order
from breadth_retrieval import WeightedIndex, normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from golden_scale import parse_batch
from hill_evaluate import verify_checkpoint
from hill_model import assert_inputs, bounded_stop, diversity_order
from hill_multiview_menus import candidate_menus, record_measure
from hill_panels import menu_views
from teacher import CATALOG, FOLDER, PROGRESS, RELEASE, SOURCE_TASK, update_current


def eligible_rows(config):
    guard = set(read_json(ROOT / config["fit_guard"])["family_ids"])
    excluded = set()
    for panel in config["exclude"]:
        for row in normalized_rows(panel):
            excluded.add(row["group"])
            if row["expected"]:
                excluded.add(row["expected"].rpartition("/")[0])
    for checkpoint in config["checkpoints"]:
        directory = verify_checkpoint(checkpoint)
        excluded.update(event["group"] for event in read_json(directory / "training.json")["events"])
    allowed = guard - excluded
    return [row for row in normalized_rows(config["panel"]) if row["group"] in allowed]


def select_exact(rows, config):
    sourced = [row for row in rows if row["scope_evidence"] in {"direct_category", "observed_family"}]
    exact = diversity_order(sourced, config["exact_target"], config["seed"])
    assigned = {row["group"] for row in exact}
    exact.extend(diversity_order(rows, config["exact_target"] - len(exact), config["seed"], excluded=assigned))
    if len(exact) != config["exact_target"] or len({row["group"] for row in exact}) != len(exact):
        raise ValueError("The complete exact benchmark cannot be populated with distinct protected families")
    return exact


def review_fixtures(rows, exact, catalog, config):
    assigned = {row["group"] for row in exact}
    labels = defaultdict(list)
    for leaf in catalog.leaves:
        labels[leaf.rpartition("/")[0]].append(leaf)
    templates = diversity_order(rows, len({row["group"] for row in rows}) - len(assigned),
                                config["seed"] + 1, excluded=assigned)
    result = []
    for template in templates:
        family = template["group"]
        locale = template["fixture_language"]
        leaves = sorted(labels[family], key=lambda leaf: order(config["seed"], leaf))
        captions = {}
        for leaf in leaves:
            captions.setdefault(folding(catalog.nodes[leaf][locale]), leaf)
        if len(captions) < 2:
            continue
        pair = tuple(list(captions.values())[:2])
        fixture = make_review(catalog, family, pair, locale, 0, len(result) + 1)
        result.append({**fixture, "id": f"broad-confirmation-control-{len(result)+1:04}",
                       "source": template["source"], "format": template["format"],
                       "layout": "supplier-shaped review", "scope_evidence": template["scope_evidence"]})
        if len(result) == config["review_target"]:
            return result
    raise ValueError("Not enough distinct families for the ambiguous control population")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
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
    rows = eligible_rows(config)
    exact = select_exact(rows, config)
    controls = review_fixtures(rows, exact, catalog, config)
    rejected = Counter()
    with TemporaryDirectory(dir=FOLDER, prefix="broad-confirmation-") as temporary:
        normalized = [row for _, row in parse_batch(controls, catalog, iter_file_products, Path(temporary), rejected)]
    if len(normalized) != len(controls) or rejected:
        raise ValueError(f"The supplier readers altered review fixture evidence: {dict(rejected)}")
    selected = exact + normalized
    indexed, lexical = WeightedIndex(catalog, terms), ProductSearch(catalog)
    roles = RoleRetrieval(catalog, lexical, "role_chars")
    metrics = defaultdict(Counter)
    offers = []
    progress_at = started

    for row in selected:
        if monotonic() >= stop:
            raise TimeoutError("Incomplete broad shortlist freeze")
        source = menu_views(indexed, row, terms, evidence_terms)
        candidates = candidate_menus(row, source, lexical, roles, product_fields)["fused_eight"]
        for key in ("all", row["scope_evidence"]):
            record_measure(metrics[key], candidates, candidates, row["expected"])
        offers.append({"id": row["id"], "menus": {"fused_eight": candidates}})
        if monotonic() - progress_at > 25:
            progress_at = monotonic()
            update_current(phase=f"Verified {len(offers)} menus across new protected product families",
                           hill_metrics={"broad protected candidate lists": len(offers)}, device="cpu")
    if len({row["group"] for row in selected}) != len(selected):
        raise ValueError("The protected sample repeats related product families")
    output = FOLDER / f"{config['id']}.json"
    report = {"panel": persist(FOLDER / f"{config['id']}-evidence.jsonl.gz", selected),
              "menus": persist(FOLDER / f"{config['id']}-menus.jsonl.gz", offers),
              "review_inputs": persist(FOLDER / f"{config['id']}-review-fixtures.jsonl.gz", controls),
              "quality_scope": Counter(row["scope_evidence"] for row in selected),
              "origins_exact": Counter(row["scope_evidence"] for row in exact),
              "exact": len(exact), "controls": len(normalized), "branches": len({row["group"].split("/")[0] for row in selected}),
              "formats": Counter(row["format"] for row in selected),
              "languages": Counter(row["fixture_language"] for row in selected),
              "sources": Counter(row.get("source", "unavailable") for row in selected),
              "pool_families": len({row["group"] for row in rows}), "metrics": metrics, "seconds": monotonic() - started}
    write_json(output, report)
    update_current(phase=f"Froze {len(selected)} independently held-out quality references",
                   breadth_datasets={"new exact product references": len(exact), "new ambiguous controls": len(normalized)},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
