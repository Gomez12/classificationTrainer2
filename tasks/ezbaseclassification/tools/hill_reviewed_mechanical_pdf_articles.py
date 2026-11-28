"""Freeze independently reviewed fastener and bearing evidence from verified PDF cells."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import re
import sys
from time import monotonic

from breadth_retrieval import WeightedIndex, normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_downloaded_pdf_article_tables import GTIN
from hill_evaluate import verify_checkpoint, verify_panel_exposure
from hill_model import assert_inputs
from hill_multiview_menus import candidate_menus
from hill_panels import menu_views
from hill_reviewed_pdf_products import extract_pages, fold
from teacher import FOLDER, RELEASE, update_current


def source_rows(descriptor):
    by_id = defaultdict(list)
    for row in normalized_rows(descriptor):
        by_id[row["product_id"]].append(row)
    return by_id


def verify_cell(page, row):
    lines = page.splitlines()
    line = lines[row["line"] - 1]
    position = row["column"] - 1
    if row["kind"] == "printed GTIN":
        value = GTIN.match(line, position)
        return value is not None and "".join(value.groups()) == row["product_id"]
    return fold(line[position:]) == fold(row["product_id"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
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
    valid = set(catalog.leaves)
    reviewed, groups = [], set()
    excluded, offers = {}, Counter()

    def menu(text, locale):
        row = {"evidence": text, "language": locale}
        return candidate_menus(row, menu_views(index, row, terms, evidence_terms), lexical, role,
                               product_fields)["fused_eight"]

    for supplier, source in config["sources"].items():
        pdf = ROOT / source["pdf"]
        pages = extract_pages(pdf)
        locations = source_rows(source["identities"])
        for duplicate in source.get("excluded_identity_conflicts", ()):
            cells = locations[duplicate]
            if len(cells) < 2 or any(not verify_cell(pages[row["page"] - 1], row) for row in cells):
                raise ValueError("The recorded duplicate PDF identity no longer verifies")
            excluded[duplicate] = cells
        for case in source["cases"]:
            identity = case["product_id"]
            cells = locations[identity]
            if len(cells) != 1 or cells[0]["page"] != case["page"]:
                raise ValueError("An observation lacks a unique verified PDF article location")
            row = cells[0]
            page = pages[case["page"] - 1]
            if not verify_cell(page, row) or any(fold(cue) not in fold(page) for cue in case["cues"]):
                raise ValueError(f"Page evidence did not verify for {supplier} {identity}")
            leaf = case["expected"]
            group = leaf.rpartition("/")[0]
            if leaf not in valid or group in groups:
                raise ValueError("A reviewed PDF class is invalid or reuses a protected case family")
            groups.add(group)
            anchor = sha256(f"{config['inputs'][source['pdf']]}|{identity}".encode()).hexdigest()
            original = f"Model: {identity} | Brand: {supplier}"
            enriched = case["descriptive_evidence"]
            before, after = menu(original, source["language"]), menu(enriched, source["language"])
            if any(len(options) != len(set(options)) or set(options) - valid for options in (before, after)):
                raise ValueError("A PDF evaluation menu contains an invalid catalog option")
            offers["exact choice with identifier and brand"] += leaf in before
            offers["exact choice with verified table evidence"] += leaf in after
            reviewed.append({"id": f"pdf-mechanical-{anchor[:20]}", "group": group, "kind": "exact",
                             "product_id": identity, "source": supplier, "expected": leaf,
                             "language": source["language"], "fixture_language": source["language"],
                             "format": "verified mechanical PDF table", "evidence": original,
                             "challenger_evidence": enriched, "menu": before, "candidate_menu": after,
                             "scope_evidence": supplier, "location": row, "source_sha256": config["inputs"][source["pdf"]],
                             "source_group_sha256": anchor, "rationale": case["rationale"]})

    verify_panel_exposure({row["id"]: row for row in reviewed}, verify_checkpoint(config["adapter"]))
    output = persist(FOLDER / f"{config['id']}-reviewed-pdf-articles.jsonl.gz", reviewed)
    path = FOLDER / f"{config['id']}.json"
    write_json(path, {"catalog": catalog.version, "panel": output, "offers": offers,
                      "excluded_duplicate_identities": excluded,
                      "by_supplier": Counter(row["source"] for row in reviewed), "training_eligible": False,
                      "seconds": monotonic() - started})
    update_current(phase=f"Verified {output['records']} mechanical PDF products in separate catalog families",
                   hill_metrics=dict(offers), provenance={"path": path.relative_to(ROOT).as_posix(),
                                                          "sha256": digest(path)}, device="cpu")


if __name__ == "__main__":
    main()
