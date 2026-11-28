"""Freeze a paired native panel from independently reviewed Würth description evidence."""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys
from time import monotonic

from breadth_retrieval import WeightedIndex, normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_evaluate import verify_checkpoint, verify_panel_exposure
from hill_model import assert_inputs
from hill_multiview_menus import candidate_menus
from hill_panels import menu_views
from hill_reviewed_pdf_products import fold
from teacher import FOLDER, RELEASE, update_current


def literal_description(location, identity, printed):
    page, line, expected = location
    row = printed[identity, page, line]
    if fold(row["description"]) != fold(expected):
        raise ValueError(f"Independently reviewed description no longer matches {identity} at {page}:{line}")
    return row


def freeze(config, catalog, index, lexical, role, terms, evidence_terms, product_fields):
    printed = {(row["product_id"], row["page"], row["line"]): row
               for row in normalized_rows(config["printed_rows"])}
    reviewed = {row["product_id"]: row for row in normalized_rows(config["reviewed_descriptions"])}
    cases = []
    offers = Counter()
    groups = set()

    def menu(text):
        row = {"evidence": text, "language": "en"}
        return candidate_menus(row, menu_views(index, row, terms, evidence_terms), lexical, role,
                               product_fields)["fused_eight"]

    for plan in config["cases"]:
        identity, expected = plan["product_id"], plan["expected"]
        adju = reviewed.get(identity)
        status = adju["disposition"] if adju else "single source row"
        if status != plan["disposition"]:
            raise ValueError(f"Source description status differs for {identity}")
        group = expected.rpartition("/")[0] if expected else plan["group"]
        if expected and (expected not in catalog.leaves or fold(catalog.labels(expected, "en")[-1]) != fold(plan["caption"])):
            raise ValueError(f"The manually verified exact catalogue path differs for {identity}")
        if group in groups:
            raise ValueError(f"The native panel cannot reuse the same evaluation group: {group}")
        groups.add(group)
        source = literal_description(plan["reference"], identity, printed)
        enrichment = [literal_description(location, identity, printed) for location in plan["additional"]]
        if status == "conflicting physical evidence" and (not enrichment or expected):
            raise ValueError(f"Both contradictory descriptions must be present and the class unassigned: {identity}")
        reference = f"Product: {source['description']} | Model: {identity} | Brand: Würth"
        extra = "".join(f" | Description: {row['description']}" for row in enrichment)
        candidate = reference + extra
        before, after = menu(reference), menu(candidate) if extra else menu(reference)
        offers["reference exact option offered"] += bool(expected and expected in before)
        offers["all evidence exact option offered"] += bool(expected and expected in after)
        digest_id = sha256(f"wurth|{config['printed_rows']['sha256']}|{identity}".encode()).hexdigest()[:20]
        cases.append({"id": f"pdf-wurth-description-{digest_id}", "product_id": identity, "group": group,
                      "kind": "exact" if expected else "review", "expected": expected, "language": "en",
                      "fixture_language": "en", "format": "Würth PDF product description",
                      "scope_evidence": status, "evidence": reference, "challenger_evidence": candidate,
                      "menu": before, "candidate_menu": after, "locations": [source, *enrichment],
                      "rationale": plan["rationale"]})
    return cases, offers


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
    cases, offers = freeze(config, catalog, index, lexical, role, terms, evidence_terms, product_fields)
    verify_panel_exposure({row["id"]: row for row in cases}, verify_checkpoint(config["adapter"]))
    path = FOLDER / f"{config['id']}.json"
    panel = persist(path.with_suffix(".jsonl.gz"), cases)
    write_json(path, {"panel": panel, "offers": offers, "groups": len({row["group"] for row in cases}),
                      "scopes": Counter(row["scope_evidence"] for row in cases), "training_eligible": False,
                      "seconds": monotonic() - started})
    update_current(phase=f"Froze {len(cases)} reviewed printed product groups", hill_metrics=dict(offers),
                   provenance={"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)}, device="cpu")


if __name__ == "__main__":
    main()
