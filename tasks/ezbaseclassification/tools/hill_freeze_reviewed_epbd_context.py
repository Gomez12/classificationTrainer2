"""Freeze independently reviewed building-products evidence from an EPBD workbook."""

import argparse
from collections import Counter
from pathlib import Path
import sys
from time import monotonic

from breadth_retrieval import WeightedIndex, normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_epbd_workbook_context import source_articles
from hill_evaluate import verify_checkpoint, verify_panel_exposure
from hill_model import assert_inputs
from hill_multiview_menus import candidate_menus
from hill_panels import menu_views
from teacher import FOLDER, RELEASE, update_current


def prepare(config, catalog, workbook, retrieve):
    glossary, raw, _ = source_articles(workbook)
    locations = {(row["sheet"], row["row"]): row for row in raw}
    skipped = {row["product_id"] for panel in config["previous_panels"]
               for row in normalized_rows(panel) if row.get("product_id")}
    reviewed_text = {row["evidence"] for panel in config["previous_panels"] for row in normalized_rows(panel)}
    candidates = {row["product_id"]: row for row in normalized_rows(config["sample"])}
    seen, visits = set(), Counter()
    for review in config["reviews"]:
        item = candidates[review["product_id"]]
        site = item["sheet"], item["row"]
        proof = locations[site]
        labels = glossary.get(item["external_code"], {})
        anchor = labels.get("nl")
        if (item["product_id"] in skipped or item["product_id"] in seen or item["evidence"] in reviewed_text
                or any(item[key] != proof[key] for key in ("product_id", "brand", "product_name", "external_code"))
                or labels != item["external_context"] or review["category"] != anchor):
            raise ValueError("The reviewed EPBD record is ineligible or differs from the frozen workbook")
        group = review["group"]
        seen.add(item["product_id"])
        visits[group] += 1
        if visits[group] > 2:
            raise ValueError("Repeated reviewed EPBD product family")
        expected = review["expected"]
        if expected and (expected not in catalog.leaves or expected.rpartition("/")[0] != group):
            raise ValueError("The physically verified product does not resolve into the current EZ-base catalog")
        original = item["evidence"]
        context = f"{original} | Description: EPBD source group, {anchor}" if anchor else original
        reference = retrieve(original)
        proposed = retrieve(context) if context != original else reference
        yield {**item, "group": group, "expected": expected, "label_status": "teacher-reviewed",
               "scope_evidence": "physically corroborated exact" if expected else "no verified exact product type",
               "fixture_language": "und", "language": "und", "kind": "exact" if expected else "review",
               "format": "EPBD Excel workbook", "source": workbook.name,
               "location": f"{item['sheet']}:{item['row']}", "rationale": review["rationale"],
               "evidence": original, "challenger_evidence": context, "menu": reference, "candidate_menu": proposed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog, terms
    from runtime.retrieval import ProductSearch, evidence_terms
    from runtime.role_retrieval import RoleRetrieval, product_fields

    catalog = Catalog(ROOT / config["current_catalog"])
    weights, lexical = WeightedIndex(catalog, terms), ProductSearch(catalog)
    roles = RoleRetrieval(catalog, lexical, "role_chars")
    workbook = ROOT / config["workbook"]

    def retrieve(text):
        row = {"evidence": text, "language": "und"}
        return candidate_menus(row, menu_views(weights, row, terms, evidence_terms),
                               lexical, roles, product_fields)["fused_eight"]

    cases = list(prepare(config, catalog, workbook, retrieve))
    verify_panel_exposure({row["id"]: row for row in cases}, verify_checkpoint(config["adapter"]))
    counts = Counter()
    for row in cases:
        expected = row["expected"]
        counts.update({"articles": 1, "eligible": bool(expected),
                       "review controls": expected is None,
                       "reference exact offered": expected is not None and expected in row["menu"],
                       "context exact offered": expected is not None and expected in row["candidate_menu"],
                       "changed menus": row["menu"] != row["candidate_menu"]})
    receipt = FOLDER / f"{config['id']}.json"
    panel = persist(receipt.with_suffix(".jsonl.gz"), cases)
    write_json(receipt, {"catalog": catalog.version, "panel": panel, "counts": counts,
                         "native_groups": len({row["group"] for row in cases}),
                         "source": {"path": config["workbook"], "sha256": config["inputs"][config["workbook"]]},
                         "training_eligible": False, "seconds": monotonic() - started})
    update_current(phase=f"Froze {len(cases)} native EPBD articles with checked catalog references",
                   hill_metrics=dict(counts), device="cpu",
                   provenance={"path": receipt.relative_to(ROOT).as_posix(), "sha256": digest(receipt)})


if __name__ == "__main__":
    main()
