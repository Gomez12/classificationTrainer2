"""Prepare option order changes that follow independently corroborated supplied evidence."""

import argparse
from collections import Counter
from pathlib import Path
import sys
from time import monotonic

from breadth_retrieval import normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_model import assert_inputs
from hill_project_repeated_group_title import projection
from hill_replay_conflicting_supplier_titles import reason
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.assortment_fields import AssortmentFields
from teacher import FOLDER, RELEASE, update_current


def prioritized(row, matcher, catalog):
    route, menu = row["evidence"], row["menu"]
    _, named = projection(route, menu, matcher)
    corroborated = named or matcher.match(route)
    if corroborated not in menu or menu[0] == corroborated or reason(row, matcher, catalog):
        return menu
    return [corroborated, *(choice for choice in menu if choice != corroborated)]


def collect(dataset, scope, matcher, catalog, *, missing=None):
    counts, cases = Counter(), []
    for row in normalized_rows(dataset):
        target = row["expected"]
        if missing is not None and target not in missing:
            continue
        initial = row["menu"]
        revised = prioritized(row, matcher, catalog)
        if set(initial) != set(revised) or len(initial) != len(revised):
            raise ValueError("An experimental order change altered the offered options")
        counts.update({"checked": 1, "changed": initial != revised,
                       "eligible": bool(target), "controls changed": not target and initial != revised,
                       "existing exact first": bool(target and initial and initial[0] == target)})
        if missing is not None:
            missing.remove(target)
            if initial == revised:
                continue
        cases.append({**row, "candidate_menu": revised})
    descriptor = persist(FOLDER / f"{scope}-option-order-panel.jsonl.gz", cases)
    result = {"panel": descriptor, "metrics": counts, "families": len({row["group"] for row in cases})}
    if missing is not None:
        result["sweep_plan"] = persist(FOLDER / f"{scope}-option-order-sweep.jsonl.gz",
                                       ({**row, "menu": row["candidate_menu"]} for row in cases))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog
    from runtime.product_names import DESCRIPTION_FIELDS, TITLE_FIELDS

    catalog = Catalog(ROOT / config["current_catalog"])
    matcher = AssortmentFields(catalog, TITLE_FIELDS | {"artikelname", "nom", "dénomination",
                                                       "artikelbezeichnung", "product name", "product"},
                               DESCRIPTION_FIELDS)
    inventory = read_json(ROOT / config["coverage"]["path"])
    missing = {row["path"] for row in normalized_rows(inventory["per_leaf"]) if not row["observed_exact"]}
    original_missing = len(missing)
    reports = {}
    for scope, ref in config["diagnostic_panels"].items():
        reports[scope] = collect(ref, f"{config['id']}-{scope}", matcher, catalog, missing=missing)
    for scope, ref in config["confirmation_panels"].items():
        reports[scope] = collect(ref, f"{config['id']}-{scope}", matcher, catalog)
    if missing:
        raise ValueError("The residual class ledger is not represented by the frozen source probes")
    path = FOLDER / f"{config['id']}.json"
    write_json(path, {"catalog": catalog.version, "residual_catalog_classes": original_missing, "panels": reports,
                      "new_model_forwards": 0, "seconds": monotonic() - started})
    update_current(phase="Prepared unchanged candidate sets with corroborated option order recorded",
                   hill_metrics={key: entry["metrics"]["changed"] for key, entry in reports.items()},
                   provenance={"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)}, device="cpu")


if __name__ == "__main__":
    main()
