"""Rebuild product menus with separately labelled, verified PDF parent context."""

import argparse
from collections import Counter
from pathlib import Path
import sys
from time import monotonic

from breadth_retrieval import WeightedIndex, normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_model import assert_inputs
from hill_multiview_menus import candidate_menus
from hill_panels import menu_views
from hill_reviewed_pdf_products import extract_pages, fold
from teacher import FOLDER, RELEASE, update_current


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
    index, lexical = WeightedIndex(catalog, terms), ProductSearch(catalog)
    role = RoleRetrieval(catalog, lexical, "role_chars")
    pages = extract_pages(ROOT / config["pdf"])
    planned = config["parent_context"]
    counts = Counter()
    rows = []
    for item in normalized_rows(config["panel"]):
        reference = {**item, "evidence": item["challenger_evidence"], "menu": item["candidate_menu"]}
        candidate_text, candidate_menu = reference["evidence"], reference["menu"]
        parent = planned.get(item["product_id"])
        if parent:
            page, number, literal = parent["page"], parent["line"], parent["title"]
            location = item["locations"][0]
            if location["page"] != page or number >= location["header_line"]:
                raise ValueError("The named parent does not precede this article table on its page")
            if fold(pages[page - 1].splitlines()[number - 1]) != fold(literal):
                raise ValueError("The separately checked PDF heading no longer matches")
            candidate_text += f" | Parent assortment, includes this component: {literal}"
            query = {**reference, "evidence": candidate_text}
            candidate_menu = candidate_menus(query, menu_views(index, query, terms, evidence_terms), lexical,
                                             role, product_fields)["fused_eight"]
            counts["named parent verified"] += 1
        counts["reference exact options"] += bool(item["expected"] and item["expected"] in reference["menu"])
        counts["candidate exact options"] += bool(item["expected"] and item["expected"] in candidate_menu)
        rows.append({**reference, "challenger_evidence": candidate_text, "candidate_menu": candidate_menu,
                     "parent_location": parent})
    if counts["named parent verified"] != len(planned):
        raise ValueError("A planned parent section is missing from the frozen article panel")
    path = FOLDER / f"{config['id']}.json"
    output = persist(path.with_suffix(".jsonl.gz"), rows)
    write_json(path, {"catalog": catalog.version, "panel": output, "counts": counts,
                      "training_eligible": False, "seconds": monotonic() - started})
    update_current(phase="Verified literal product parent context and rebuilt scoped menus",
                   hill_metrics=dict(counts), device="cpu",
                   provenance={"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)})


if __name__ == "__main__":
    main()
