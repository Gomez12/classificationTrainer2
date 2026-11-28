"""Freeze real supplier product evidence before comparing short and complete BMEcat text."""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys
from time import monotonic

from breadth_retrieval import WeightedIndex, normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_compare_supplier_downloads import workbook_groups
from hill_evaluate import verify_checkpoint, verify_panel_exposure
from hill_model import assert_inputs
from hill_multiview_menus import candidate_menus
from hill_panels import menu_views
from hill_reviewed_pdf_products import fold
from teacher import FOLDER, RELEASE, update_current


def freeze(config, catalog, reader, menu):
    expected_leaves = set(catalog.leaves)
    earlier = {row["product_id"] for panel in config["prior_reviewed"] for row in normalized_rows(panel)
               if row.get("supplier_group") == config["supplier_scope"]}
    seen, groups = set(), set()
    rows, options = [], Counter()
    for name, source in config["sources"].items():
        path = ROOT / source["file"]
        metadata = {}
        records, _ = workbook_groups(path, reader, metadata)
        if config["supplier_scope"].casefold() not in fold(metadata.get("supplier", "")):
            raise ValueError(f"Source manufacturer roster does not belong to {config['supplier_scope']}")
        for review in source["reviewed"]:
            identity, leaf = review["product_id"], review["expected"]
            verified = records[identity]
            group = leaf.rpartition("/")[0] if leaf else review["semantic_group"]
            source_key = name, identity
            if len(verified) != 1 or source_key in seen or identity in earlier or group in groups:
                raise ValueError("The reviewed supplier case reuses an article or family")
            seen.add(source_key)
            groups.add(group)
            product, = verified
            if product.location != review["location"] or any(fold(cue) not in fold(product.evidence) for cue in review["cues"]):
                raise ValueError(f"Independently recorded article location or source cues differ for {identity}")
            if leaf and (leaf not in expected_leaves or fold(catalog.labels(leaf, product.language)[-1]) != fold(review["caption"])):
                raise ValueError("The verified exact match differs from the current catalog")
            short = " | ".join(chunk for chunk in product.evidence.split(" | ") if chunk.startswith(("Name: ", "Brand: ")))
            if not short.startswith("Name: ") and " | Name: " not in short:
                raise ValueError("A reviewed comparison lacks a sold title")
            choices, expanded = menu(short, product.language), menu(product.evidence, product.language)
            key = sha256(f"{config['supplier_scope']}|{name}|{identity}".encode()).hexdigest()
            options["original exact choice"] += bool(leaf and leaf in choices)
            options["complete exact choice"] += bool(leaf and leaf in expanded)
            rows.append({"id": f"native-bmecat-{key[:20]}", "source_group_sha256": key, "group": group,
                         "product_id": identity, "source": source["file"], "source_location": product.location,
                         "supplier_group": config["supplier_scope"], "manufacturer": name, "expected": leaf,
                         "language": product.language, "fixture_language": product.language,
                         "format": "native distributor BMEcat XML", "kind": "exact" if leaf else "review",
                         "scope_evidence": "verified exact " + name if leaf else "missing or unsupported exact evidence " + name,
                         "rationale": review["rationale"], "evidence": short, "challenger_evidence": product.evidence,
                         "menu": choices, "candidate_menu": expanded})
    verify_panel_exposure({row["id"]: row for row in rows}, verify_checkpoint(config["adapter"]))
    return rows, options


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
    from tasks.ezbaseclassification.deliverables.agenttrained.runtime.downloaded_supplier import records_for

    catalog = Catalog(ROOT / config["current_catalog"])
    index, lexical = WeightedIndex(catalog, terms), ProductSearch(catalog)
    role = RoleRetrieval(catalog, lexical, "role_chars")

    def options(text, language):
        row = {"evidence": text, "language": language}
        return candidate_menus(row, menu_views(index, row, terms, evidence_terms), lexical, role,
                               product_fields)["fused_eight"]

    rows, offers = freeze(config, catalog, records_for, options)
    report = FOLDER / f"{config['id']}.json"
    panel = persist(report.with_suffix(".jsonl.gz"), rows)
    write_json(report, {"catalog": catalog.version, "panel": panel, "offers": offers,
                        "groups": len({row["group"] for row in rows}), "kinds": Counter(row["kind"] for row in rows),
                        "manufacturers": Counter(row["manufacturer"] for row in rows),
                        "training_eligible": False, "seconds": monotonic() - started})
    update_current(phase=f"Verified {len(rows)} distributor BMEcat product identities and paired evidence views",
                   hill_metrics=dict(offers), device="cpu",
                   provenance={"path": report.relative_to(ROOT).as_posix(), "sha256": digest(report)})


if __name__ == "__main__":
    main()
