"""Prepare a minimal DATANORM word-boundary repair for the same reviewed items."""

import argparse
from collections import Counter
from pathlib import Path
from time import monotonic

from breadth_retrieval import WeightedIndex
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_confidence_fit import rows
from hill_datanorm_text_join_trial import compare_file
from hill_model import assert_inputs, bounded_stop
from hill_multiview_menus import candidate_menus
from hill_panels import menu_views
from tasks.ezbaseclassification.deliverables.Cliscript.classify import load_reference, terms
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.datanorm_text import finish_title_token
from teacher import FOLDER, PROGRESS, update_current

from runtime.retrieval import ProductSearch, evidence_terms
from runtime.role_retrieval import RoleRetrieval, product_fields


def prepare(config, catalog, stop):
    repaired, inventory = compare_file(ROOT / config["original"], stop, finish_title_token)
    weighted, lexical = WeightedIndex(catalog, terms), ProductSearch(catalog)
    roles = RoleRetrieval(catalog, lexical, "role_chars")
    panel, counts = [], Counter()
    for row in rows(config["previous_panel"]):
        if row["format"] != "datanorm":
            continue
        product = repaired[row["product_id"]]
        if product.location != row["location"] or product.language != row["language"]:
            raise ValueError("A proposed source fragment repair changed its original identity or language")
        altered = {**row, **vars(product), "id": row["id"] + "-token", "format": "datanorm-token"}
        views = menu_views(weighted, altered, terms, evidence_terms)
        menu = candidate_menus(altered, views, lexical, roles, product_fields)["fused_eight"]
        new = sorted(set(menu) - set(row["menu"]))
        counts.update({"groups": 1, "changed_evidence": altered["evidence"] != row["evidence"],
                       "changed_menu": menu != row["menu"], "added_candidates": len(new),
                       "unreviewed_additions": sum(leaf not in row["forbidden_paths"] and leaf != row["expected"]
                                                   for leaf in new)})
        panel.append({**altered, "menu": menu, "previous_id": row["id"], "newly_offered": new})
    return panel, counts, inventory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    started = monotonic()
    stop = bounded_stop(started, config, read_json(PROGRESS), reserve=25)
    catalog = load_reference("cpu")[2]
    panel, results, inventory = prepare(config, catalog, stop)
    target = FOLDER / f"{config['id']}.json"
    write_json(target, {"catalog": catalog.version, "preparation": results, "inventory": inventory,
                        "panel": persist(target.with_suffix(".jsonl.gz"), panel), "new_model_forwards": 0,
                        "seconds": monotonic() - started})
    update_current(phase="Prepared a minimal repair for interrupted DATANORM tokens",
                   hill_metrics=dict(results), device="cpu",
                   provenance={"path": target.relative_to(ROOT).as_posix(), "sha256": digest(target)})


if __name__ == "__main__":
    main()
