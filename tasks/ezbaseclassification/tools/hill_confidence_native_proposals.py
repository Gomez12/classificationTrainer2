"""Propose real calibration examples from the explicitly unreviewed training pool."""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys
from time import monotonic

from breadth_datasets import folding, order
from breadth_retrieval import WeightedIndex
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from golden_input_scope import COMPATIBILITY, DESCRIPTION_FIELDS, FORMATS, TITLE_FIELDS, CaptionIndex, pool_records
from hill_confidence_fit import rows
from hill_model import assert_inputs, bounded_stop
from hill_multiview_menus import candidate_menus
from hill_panels import menu_views
from teacher import FOLDER, PROGRESS, RELEASE, update_current
from training_evidence_identity import training_evidence_key


def title_hint(index, evidence):
    hints = set()
    for segment in evidence.split(" | "):
        field, _, value = segment.partition(": ")
        if field.casefold() not in TITLE_FIELDS | DESCRIPTION_FIELDS:
            continue
        folded = folding(COMPATIBILITY.split(value, maxsplit=1)[0])
        words = tuple(folded.split())
        if words in index.lookup:
            hints.add(index.lookup[words][0])
    return next(iter(hints)) if len(hints) == 1 else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    started = monotonic()
    progress = read_json(PROGRESS)
    deadline = bounded_stop(started, config, progress, reserve=25)
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog, terms
    from runtime.retrieval import ProductSearch, evidence_terms
    from runtime.role_retrieval import RoleRetrieval, product_fields

    catalog = Catalog(ROOT / config["current_catalog"])
    captions = CaptionIndex(catalog)
    protected = set(read_json(ROOT / config["protection_registry"])["family_ids"])
    protected_ids, protected_evidence = set(), set()
    for descriptor in config["excluded_panels"]:
        for row in rows(descriptor):
            protected.add(row["group"])
            if row["expected"]:
                protected.add(row["expected"].rpartition("/")[0])
            if row.get("product_id"):
                protected_ids.add(row["product_id"].strip().casefold())
            protected_evidence.add(training_evidence_key(row))
    best = {}
    counts = Counter()
    for source, group, product in pool_records(config, progress):
        if monotonic() >= deadline:
            raise TimeoutError("The fingerprinted real training pool was not scanned in the available time")
        counts["scanned"] += 1
        product_id = product["product_id"]
        if product["reason"] or not product_id or product_id.casefold().strip() in protected_ids:
            continue
        evidence = product["evidence"]
        hint = title_hint(captions, evidence)
        if not hint:
            continue
        family = hint.rpartition("/")[0]
        if family in protected or training_evidence_key(product) in protected_evidence:
            counts["excluded overlap"] += 1
            continue
        key = source, family
        rank = order(config["seed"], group)
        if key not in best or rank < best[key][0]:
            group_hash = sha256(group.encode()).hexdigest()
            best[key] = (rank, {
                **product, "id": f"calibration-source-{group_hash[:24]}", "source": source,
                "supplier_group": product["supplier_id"] or source, "source_group_sha256": group_hash,
                "source_sha256": progress["input_fingerprints"][f"DirtyInputData/{source}"],
                "fixture_language": product["language"], "format": FORMATS[progress["source_profile"][source]["format"]],
                "proposed_path": hint,
            })
    index, lexical = WeightedIndex(catalog, terms), ProductSearch(catalog)
    roles = RoleRetrieval(catalog, lexical, "role_chars")
    selections, occupied = Counter(), set()
    proposed = []
    for _, row in sorted(best.values(), key=lambda value: value[0]):
        source = row["source"]
        family = row["proposed_path"].rpartition("/")[0]
        if selections[source] >= config["source_limit"] or family in occupied:
            continue
        if monotonic() >= deadline:
            raise TimeoutError("The real training candidates did not finish retrieval in the available time")
        views = menu_views(index, row, terms, evidence_terms)
        row["menu"] = candidate_menus(row, views, lexical, roles, product_fields)["fused_eight"]
        proposed.append(row)
        selections[source] += 1
        occupied.add(family)
    output = FOLDER / f"{config['id']}.json"
    report = {
        "catalog": catalog.version, "purpose": "proposals_only",
        "panel": persist(output.with_suffix(".jsonl.gz"), proposed),
        "sources": selections, "languages": Counter(row["language"] for row in proposed),
        "formats": Counter(row["format"] for row in proposed), "counts": counts,
        "independent_family_candidates": len({family for _, family in best}),
        "new_model_forwards": 0, "seconds": monotonic() - started,
    }
    write_json(output, report)
    update_current(phase="Proposed real source product groups that require manual class verification",
                   hill_metrics={"real supplier proposals": len(proposed)},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
