"""Recover archived source facts for exact-menu misses with different issued captions."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys
from time import monotonic

from breadth_datasets import folding
from breadth_retrieval import normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_catalog_collision_evidence import audit_cue
from hill_model import assert_inputs
from hill_reference_roles import SUPPLY_FIELDS, evidence_without_reference, is_reference_only
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.assortment_fields import AssortmentFields
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.catalog_evidence import literal
from teacher import FOLDER, RELEASE, update_current


MECHANISMS = {"different sibling", "different family in department", "different department"}


def product_fields(evidence, title_fields):
    titles, described, references = set(), set(), []
    for chunk in evidence.split(" | "):
        key, separator, value = chunk.partition(": ")
        if not separator or not value:
            continue
        name = literal(key)
        if is_reference_only(value):
            references.append(value)
        elif name in title_fields:
            titles.add(literal(value.rstrip(".;")))
        elif folding(key) in SUPPLY_FIELDS:
            described.add(literal(value.rstrip(".;")))
    return titles, described, references


def caption_relation(catalog, case, scanned, title_fields, typed):
    source = scanned["evidence"]
    expected, predicted = case["expected"], case["prediction"]
    titles, sold, references = product_fields(source, title_fields)
    expected_titles, predicted_titles = (
        {literal(caption) for caption in catalog.nodes[path].values()} for path in (expected, predicted))
    options = set(case["menu"])
    if expected not in options or predicted not in options:
        raise ValueError("This case requires distinct expected and issued paths inside the original menu")
    cue, proof = audit_cue(source, case, catalog, typed)
    if len(sold) == 1 and sold <= expected_titles and sold.isdisjoint(predicted_titles):
        relation = "exact supplied-item field supports target name"
    elif titles & expected_titles and titles.isdisjoint(predicted_titles):
        relation = "exact title supports target name"
    elif titles & predicted_titles and titles.isdisjoint(expected_titles):
        relation = "exact title supports issued caption instead"
    else:
        relation = "no discriminating exact sold caption"
    return {"title_relation": relation, "typed_context": cue, "proof": proof,
            "reference_only_fields": references, "projectable_reference": evidence_without_reference(source) != source,
            "source_format": scanned.get("format"), "evidence": source}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog
    from runtime.product_names import DESCRIPTION_FIELDS, TITLE_FIELDS

    catalog = Catalog(ROOT / config["current_catalog"])
    names = TITLE_FIELDS | {"nom", "dénomination", "artikelbezeichnung", "product"}
    typed = AssortmentFields(catalog, names, DESCRIPTION_FIELDS)
    caches, outcomes = {}, []
    counts = defaultdict(Counter)
    for case in normalized_rows(config["misses"]):
        mechanism = case["mechanism"]
        if mechanism not in MECHANISMS:
            continue
        descriptor = config["source_sets"][case["source"]]
        if descriptor["path"] not in caches:
            caches[descriptor["path"]] = {row["id"]: row for row in normalized_rows(descriptor)}
        archived = caches[descriptor["path"]][case["id"]]
        if any(archived[key] != case[key] for key in ("group", "expected")):
            raise ValueError(f"Original evidence belongs to a different product: {case['id']}")
        if "menu" in archived and archived["menu"] != case["menu"]:
            raise ValueError(f"Original choices changed: {case['id']}")
        relation = caption_relation(catalog, case, archived, names, typed)
        for group in ("all", mechanism, case["scope"]):
            counts[group].update({"cases": 1, relation["title_relation"]: 1,
                                  relation["typed_context"]: 1,
                                  "reference projection applies": relation["projectable_reference"]})
        outcomes.append({**case, **relation, "source_fixture": descriptor})
    if len(outcomes) != config["expected_records"]:
        raise ValueError("The analysis did not cover every in-scope distinct-caption miss")
    path = FOLDER / f"{config['id']}.json"
    records = persist(path.with_suffix(".jsonl.gz"), outcomes)
    write_json(path, {"catalog": catalog.version, "cases": len(outcomes),
                      "families": len({row["group"] for row in outcomes}), "counts": counts,
                      "recovered_evidence": records, "new_model_forwards": 0,
                      "seconds": monotonic() - started})
    update_current(phase=f"Verified original product names and hierarchy for {len(outcomes)} distinct-caption misses",
                   hill_metrics=dict(counts["all"]), device="cpu",
                   provenance={"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)})


if __name__ == "__main__":
    main()
