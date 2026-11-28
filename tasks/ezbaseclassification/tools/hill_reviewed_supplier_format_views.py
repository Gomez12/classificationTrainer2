"""Freeze two native format views of the same independently reviewed supplier article."""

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
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.catalog_evidence import literal
from teacher import FOLDER, RELEASE, update_current


def relevant_rows(descriptor, edition, selected):
    rows = {}
    for row in normalized_rows(descriptor):
        key = row["product_id"]
        if row["source"] != edition or key not in selected:
            continue
        if key in rows:
            raise ValueError("A reviewed identity appears more than once within the same edition")
        rows[key] = row
    if rows.keys() != selected:
        raise ValueError("A reviewed product is missing from the exact cross-format join")
    return rows


def prepare(config, catalog, options):
    reviewed = {item["product_id"]: item for item in config["reviewed"]}
    joined = relevant_rows(config["matched_records"], config["edition"], reviewed.keys())
    if len(reviewed) != len(config["reviewed"]):
        raise ValueError("The reviewed supplier panel reuses an article")
    previous = {row.get("product_id") for panel in config["prior_reviewed"] for row in normalized_rows(panel)
                if row.get("supplier_group") == config["source_scope"]}
    if previous & reviewed.keys():
        raise ValueError("The matched format panel reuses a previously reviewed supplier article")
    valid = set(catalog.leaves)
    cases, groups, offer_counts = [], set(), Counter()
    locale = config["language"]
    for key, review in reviewed.items():
        sample = joined[key]
        expected = review["expected"]
        group = expected.rpartition("/")[0] if expected else review["semantic_group"]
        if (expected and expected not in valid) or group in groups:
            raise ValueError("A reviewed result has an invalid or repeated family")
        groups.add(group)
        before, after = sample["source_evidence"], sample["reference_evidence"]
        if (not before or not after or not review["rationale"] or
                any(literal(cue) not in literal(after) for cue in review["cues"])):
            raise ValueError(f"Reported product evidence did not verify for {key}")
        original, complete = options(before, locale), options(after, locale)
        offer_counts["reference exact offered"] += bool(expected and expected in original)
        offer_counts["other format exact offered"] += bool(expected and expected in complete)
        offer_counts["identical menus"] += original == complete
        identity = sha256(f"{config['source_scope']}|{key}".encode()).hexdigest()
        cases.append({"id": f"matched-supplier-format-{identity[:20]}", "product_id": key, "source_group_sha256": identity,
                      "group": group, "expected": expected, "kind": "exact" if expected else "review",
                      "format": config["format"], "source": config["publisher"], "supplier_group": config["source_scope"],
                      "language": locale, "fixture_language": locale, "scope_evidence": review["scope"],
                      "evidence": before, "challenger_evidence": after, "menu": original, "candidate_menu": complete,
                      "source_location": sample["source_location"], "alternative_location": sample["reference_location"],
                      "rationale": review["rationale"], "primary_evidence": review.get("primary_evidence")})
    verify_panel_exposure({row["id"]: row for row in cases}, verify_checkpoint(config["adapter"]))
    return cases, offer_counts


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
    roles = RoleRetrieval(catalog, lexical, "role_chars")

    def options(text, locale):
        row = {"evidence": text, "language": locale}
        base = menu_views(index, row, terms, evidence_terms)
        return candidate_menus(row, base, lexical, roles, product_fields)["fused_eight"]

    cases, counts = prepare(config, catalog, options)
    panel = persist(FOLDER / f"{config['id']}.jsonl.gz", cases)
    report = FOLDER / f"{config['id']}.json"
    write_json(report, {"catalog": catalog.version, "panel": panel, "offer_counts": counts,
                        "scope": Counter(row["scope_evidence"] for row in cases),
                        "kinds": Counter(row["kind"] for row in cases), "training_eligible": False,
                        "seconds": monotonic() - started})
    update_current(phase=f"Verified two source formats on {len(cases)} reviewed articles",
                   hill_metrics=dict(counts), provenance={"path": report.relative_to(ROOT).as_posix(),
                                                        "sha256": digest(report)}, device="cpu")


if __name__ == "__main__":
    main()
