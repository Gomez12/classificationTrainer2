"""Freeze teacher-reviewed native articles with direct source location and catalog evidence."""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys
from time import monotonic
from unicodedata import normalize

from breadth_retrieval import WeightedIndex, normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_evaluate import verify_checkpoint, verify_panel_exposure
from hill_model import assert_inputs
from hill_multiview_menus import candidate_menus
from hill_panels import menu_views
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.catalog_evidence import literal
from teacher import FOLDER, INPUT, PROGRESS, RELEASE, update_current


def article_identity(item):
    return normalize("NFC", item.strip()).casefold()


def verified_cases(config, profile, catalog, retrieve):
    aliases = {article_identity(row["product_id"]) for panel in config["prior_native_panels"]
               for row in normalized_rows(panel) if row.get("product_id")}
    sample = list(normalized_rows(profile["sample"]))
    current = read_json(PROGRESS)["input_fingerprints"]
    checked_sources, seen, group_counts = set(), set(), Counter()
    for review in config["reviews"]:
        product_id = review["product_id"]
        matches = [row for row in sample if row["product_id"] == product_id and review["source_match"] in row["file"]]
        if len(matches) != 1:
            raise ValueError(f"Expected one profiled raw location for {product_id}")
        row = matches[0]
        source = row["file"]
        identity = article_identity(product_id)
        if identity in aliases or identity in seen or row["reason"]:
            raise ValueError(f"The native sample repeats a reviewed or unusable article: {product_id}")
        if source not in checked_sources:
            if digest(INPUT / source) != profile["files"][source]["sha256"] or (
                    profile["files"][source]["sha256"] != current[f"DirtyInputData/{source}"]):
                raise ValueError(f"The supplier export changed: {source}")
            checked_sources.add(source)
        if not review["rationale"] or literal(review["cue"]) not in literal(row["evidence"]):
            raise ValueError(f"Reviewed source facts did not verify at {row['location']}")
        expected = review["expected"]
        if expected and expected not in catalog.leaves:
            raise ValueError(f"A graded product refers to a missing catalog path: {product_id}")
        family = expected.rpartition("/")[0] if expected else review["semantic_group"]
        group_counts[family] += 1
        if group_counts[family] > 2:
            raise ValueError(f"The reviewed categories exceed two supplied products in {family}")
        seen.add(identity)
        key = sha256(f"{row['supplier_group']}|{identity}".encode()).hexdigest()
        menu = retrieve(row)
        if len(menu) > 8 or len(set(menu)) != len(menu) or any(path not in catalog.leaves for path in menu):
            raise ValueError("A reviewed article has an invalid shortlist")
        yield {**row, "source": source, "id": f"prospective-native-{key[:20]}", "group": family,
               "kind": "exact" if expected else "review", "format": profile["files"][source]["format"],
               "fixture_language": row["language"], "scope_evidence": "physically verified exact type" if expected
               else "withhold for inadequate or incompatible evidence", "expected": expected,
               "rationale": review["rationale"], "source_cue": review["cue"], "menu": menu,
               "source_group_sha256": key, "source_sha256": current[f"DirtyInputData/{source}"]}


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

    profile = read_json(ROOT / config["profile"]["path"])
    catalog = Catalog(ROOT / config["current_catalog"])
    index, lexical = WeightedIndex(catalog, terms), ProductSearch(catalog)
    roles = RoleRetrieval(catalog, lexical, "role_chars")

    def retrieve(row):
        return candidate_menus(row, menu_views(index, row, terms, evidence_terms), lexical, roles,
                               product_fields)["fused_eight"]

    cases = list(verified_cases(config, profile, catalog, retrieve))
    verify_panel_exposure({row["id"]: row for row in cases}, verify_checkpoint(config["adapter"]))
    path = FOLDER / f"{config['id']}.json"
    panel = persist(path.with_suffix(".jsonl.gz"), cases)
    report = {"catalog": catalog.version, "panel": panel, "groups": len({row["group"] for row in cases}),
              "training_eligible": False, "formats": Counter(row["format"] for row in cases),
              "languages": Counter(row["language"] for row in cases),
              "sources": Counter(row["source"] for row in cases), "kinds": Counter(row["kind"] for row in cases),
              "exact_offered": sum(row["expected"] in row["menu"] for row in cases),
              "seconds": monotonic() - started}
    write_json(path, report)
    update_current(phase=f"Froze {len(cases)} new manually reviewed supplier views with source IDs",
                   hill_metrics={"exact offered": report["exact_offered"], "reviewed source views": len(cases)},
                   provenance={"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)}, device="cpu")


if __name__ == "__main__":
    main()
