"""Build a title and material contrast curriculum on previously fitted catalog families."""

import argparse
from collections import Counter
from pathlib import Path
from random import Random
import sys
from time import monotonic

from breadth_retrieval import WeightedIndex, normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_department_collision_fit import verify_training_families
from hill_evaluate import verify_checkpoint
from hill_freeze_group_title_confirmation import available_families, order, populate_panel
from hill_model import assert_inputs
from hill_multiview_menus import candidate_menus
from hill_panels import menu_views
from hill_physical_variant_panels import inventory
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.assortment_fields import AssortmentFields
from teacher import FOLDER, RELEASE, update_current


def balanced_order(rows, seed):
    buckets = {eligible: sorted((row for row in rows if bool(row["expected"]) == eligible),
                                key=lambda row: order(seed, row["id"])) for eligible in (True, False)}
    while any(buckets.values()):
        for key in (True, False):
            if buckets[key]:
                yield buckets[key].pop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog, terms
    from runtime.product_names import DESCRIPTION_FIELDS, TITLE_FIELDS
    from runtime.retrieval import ProductSearch, evidence_terms
    from runtime.role_retrieval import RoleRetrieval, product_fields

    catalog = Catalog(ROOT / config["current_catalog"])
    checkpoint = verify_checkpoint(config["adapter"])
    events = read_json(checkpoint / "training.json")["events"]
    inherited = {row["group"] for row in events}
    protected = set(read_json(ROOT / config["protected_families"])["family_ids"])
    excluded = {row["group"] for descriptor in config["evaluation_panels"] for row in normalized_rows(descriptor)}
    excluded.update(path.rpartition("/")[0] for path in catalog.leaves if path.rpartition("/")[0] not in inherited)
    groups = available_families(catalog, excluded | protected)
    names = TITLE_FIELDS | {"nom", "dénomination", "artikelbezeichnung", "product"}
    matcher = AssortmentFields(catalog, names, DESCRIPTION_FIELDS)
    weighted, lexical = WeightedIndex(catalog, terms), ProductSearch(catalog)
    roles = RoleRetrieval(catalog, lexical, "role_chars")

    def retrieve(row):
        return candidate_menus(row, menu_views(weighted, row, terms, evidence_terms), lexical,
                               roles, product_fields)["fused_eight"]

    rng = Random(config["seed"])
    selected, candidates_detected, branches = populate_panel(catalog, matcher, groups, inventory(catalog),
                                                            set(), retrieve, "training",
                                                            config["quotas"], config["seed"])
    cases = []
    for row in balanced_order(selected, config["seed"]):
        menu = row["menu"].copy()
        if len(menu) < 8:
            remaining = [path for path in catalog.leaves if path not in menu]
            menu.extend(rng.sample(remaining, 8 - len(menu)))
        rng.shuffle(menu)
        cases.append({**row, "menu": menu, "possible_leaves": row["control_paths"]})
    if any(row["group"] in excluded for row in cases):
        raise ValueError("Training generated an evaluation family")
    verify_training_families(cases, inherited, protected)
    output = FOLDER / f"{config['id']}.json"
    descriptor = persist(output.with_suffix(".jsonl.gz"), cases)
    write_json(output, {"catalog": catalog.version, "training": descriptor, "families": len(cases),
                        "training_eligible": True, "branches": branches,
                        "languages": Counter(row["fixture_language"] for row in cases),
                        "modes": Counter(row["scope_evidence"] for row in cases),
                        "diagnostic_activations": candidates_detected, "seconds": monotonic() - started})
    update_current(phase=f"Prepared {len(cases)} distinct inherited families for a bounded CPU continuation",
                   hill_metrics={"training families": len(cases), "branches": len(branches)},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
