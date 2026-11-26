"""Freeze family-disjoint exact and ambiguous cases with section and group fields."""

import argparse
from collections import Counter
from itertools import chain
from pathlib import Path
import sys
from time import monotonic

from breadth_retrieval import WeightedIndex, normalized_rows, query_weights
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_catalog_section_group import SectionGroupAssortment
from hill_evaluate import verify_checkpoint, verify_panel_exposure
from hill_model import assert_inputs, bounded_stop, diversity_order
from hill_native_retrieval import merge_menu
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.assortment_fields import (
    HIERARCHY_FIELDS, AssortmentFields,
)
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.catalog_evidence import literal
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.supplied_fields import sold_item_projection
from teacher import FOLDER, PROGRESS, RELEASE, update_current


def other_path_fields(chunks, complete):
    agreement = complete.agreement
    for chunk in chunks:
        key, _, value = chunk.partition(": ")
        key = literal(key)
        if key in agreement.descriptions:
            key = literal(value.partition(": ")[0])
        if key in agreement.signature_fields or key in agreement.assortment_fields:
            return True
    return False


def derived_case(row, catalog, complete, partial):
    locale = row["fixture_language"]
    department, section, group = HIERARCHY_FIELDS[locale]
    raw = row.get("original_evidence", row["evidence"])
    chunks = raw.split(" | ")
    if other_path_fields(chunks, complete):
        return None
    target = row["expected"]
    if target:
        remaining = [chunk for chunk in chunks if literal(chunk.partition(": ")[0]) != literal(department)]
        if len(chunks) - len(remaining) != 1 or complete.match(raw) != target:
            return None
        evidence = " | ".join(remaining)
        if partial.match(evidence) != target:
            return None
        item = catalog.labels(target, locale)[-1]
        collision = any(path.rpartition("/")[0] != row["group"]
                        for path in complete.agreement.items[literal(item)])
    else:
        options = row["possible_leaves"]
        if len(options) < 2 or any(path.rpartition("/")[0] != row["group"] for path in options):
            return None
        _, section_name, group_name, _ = catalog.labels(options[0], locale)
        if (locale, literal(section_name), literal(group_name)) not in partial.unique:
            return None
        evidence = f"{raw} | {section}: {section_name} | {group}: {group_name}"
        if partial.match(evidence):
            raise ValueError("A missing-variant review case became classifiable from section and group fields")
        collision = False
    return {**row, "id": f"section-group-{row['id']}", "source_id": row["id"], "evidence": evidence,
            "original_evidence": evidence, "caption_collision": collision,
            "scope_evidence": "catalog section and group without a supplied department"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    stop = bounded_stop(started, config, read_json(PROGRESS), reserve=30)
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog, terms
    from runtime.product_names import DESCRIPTION_FIELDS, TITLE_FIELDS
    from runtime.retrieval import evidence_terms

    catalog = Catalog(ROOT / config["current_catalog"])
    complete = AssortmentFields(catalog, TITLE_FIELDS, DESCRIPTION_FIELDS)
    partial = SectionGroupAssortment(catalog, complete)
    titles, descriptions = ({literal(key) for key in source} for source in (TITLE_FIELDS, DESCRIPTION_FIELDS))
    index = WeightedIndex(catalog, terms)
    checkpoint = verify_checkpoint(config["adapter"])
    excluded = {row["group"] for row in read_json(checkpoint / "training.json")["events"]}
    for panel in config.get("excluded_family_panels", ()):
        excluded.update(row["group"] for row in normalized_rows(panel))
    pools = {"exact": [], "review": []}
    for row in normalized_rows(config["source"]):
        if row["group"] in excluded or row["fixture_language"] not in HIERARCHY_FIELDS:
            continue
        if case := derived_case(row, catalog, complete, partial):
            pools["exact" if row["expected"] else "review"].append(case)
    cohorts, used = {}, set()
    for ordinal, (name, quotas) in enumerate(config["panels"].items()):
        reviews = diversity_order(pools["review"], quotas["review"], config["seed"] + ordinal, excluded=used)
        used.update(row["group"] for row in reviews)
        collisions = diversity_order((row for row in pools["exact"] if row["caption_collision"]), quotas["collisions"],
                                     config["seed"] + ordinal, excluded=used)
        used.update(row["group"] for row in collisions)
        broad = diversity_order(pools["exact"], quotas["exact"] - len(collisions), config["seed"] + ordinal, excluded=used)
        exact = collisions + broad
        used.update(row["group"] for row in exact)
        if len(reviews) != quotas["review"] or len(exact) != quotas["exact"] or len(collisions) != quotas["collisions"]:
            raise ValueError("Could not freeze all declared exact and review families")
        cases = []
        for row in chain(exact, reviews):
            if monotonic() >= stop:
                raise TimeoutError("Section-group panel preparation exceeded its bounded time")
            raw = row["evidence"]
            _, projected, role, _ = sold_item_projection(raw, titles, descriptions)
            _, plain = index.retrieve(evidence_terms(projected), row["language"])
            weighted = index.weighted(query_weights(projected, terms), row["language"])
            menu = merge_menu(plain[:4], weighted, plain)
            cases.append({**row, "evidence": projected, "menu": menu, "role": role})
        verify_panel_exposure({row["id"]: row for row in cases}, checkpoint)
        descriptor = persist(FOLDER / f"section-group-{name}-{config.get('panel_version', 'v1')}.jsonl.gz", cases)
        cohorts[name] = {"plan": descriptor, "exact": len(exact), "review": len(reviews),
                         "families": len({row["group"] for row in cases}),
                         "caption_collisions": sum(row["caption_collision"] for row in exact),
                         "exact_offered": sum(row["expected"] in row["menu"] for row in cases if row["expected"]),
                         "languages": Counter(row["fixture_language"] for row in cases),
                         "formats": Counter(row["format"] for row in cases)}
    if len(used) != sum(cohort["families"] for cohort in cohorts.values()):
        raise ValueError("Section-group development and confirmation overlap")
    path = FOLDER / f"{config['id']}.json"
    report = {"catalog": catalog.version, "source": config["source"], "cohorts": cohorts,
              "candidate_pool": {name: len(rows) for name, rows in pools.items()},
              "training_eligible": False, "seconds": monotonic() - started}
    write_json(path, report)
    update_current(phase=f"Froze {len(used)} group-disjoint section-group cases",
                   breadth_datasets={name: cohort["families"] for name, cohort in cohorts.items()},
                   provenance={"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)}, device="cpu")


if __name__ == "__main__":
    main()
