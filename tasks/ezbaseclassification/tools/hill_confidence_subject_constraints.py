"""Freeze and measure independently verified constraints on referenced product roles."""

import argparse
from collections import Counter
from pathlib import Path
from time import monotonic

from breadth_retrieval import WeightedIndex
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_confidence_family_calibration import registered_cases
from hill_confidence_fit import rows
from hill_confidence_sold_subject_features import SoldSubjectEvidence
from hill_confidence_sold_subject_guard import compare
from hill_confidence_supplier_sample import identity
from hill_model import assert_inputs
from hill_multiview_menus import candidate_menus
from hill_panels import menu_views
from tasks.ezbaseclassification.deliverables.Cliscript.classify import load_reference, terms
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.catalog_evidence import literal
from teacher import FOLDER, PROGRESS, update_current
from training_evidence_identity import training_evidence_key

from runtime.retrieval import ProductSearch, evidence_terms
from runtime.role_retrieval import RoleRetrieval, product_fields


def freeze(config, catalog):
    source = {row["id"]: row for descriptor in config["proposals"] for row in rows(descriptor)}
    prior = [row for descriptor in config["excluded_panels"] for row in rows(descriptor)]
    excluded_ids = {identity(row["product_id"]) for row in prior if row.get("product_id")}
    excluded_evidence = {training_evidence_key(row) for row in prior}
    hashes = read_json(PROGRESS)["input_fingerprints"]
    valid_paths, groups = set(catalog.leaves), set()
    result = []
    for registered in config["constraints"]:
        row = source[registered["id"]]
        forbidden, expected = registered["forbidden_reference"], registered["exact_sold_item"]
        if ((not forbidden and not expected) or forbidden == expected
                or any(path not in valid_paths for path in (forbidden, expected) if path is not None)):
            raise ValueError("A review must specify a distinct valid referenced or supplied product class")
        if row["reason"] or row["source_sha256"] != hashes[f"DirtyInputData/{row['source']}"]:
            raise ValueError("The source article or its input export changed")
        cue = literal(registered["cue"])
        if not cue or cue not in literal(row["evidence"]) or not registered["rationale"]:
            raise ValueError("A role constraint requires verified source evidence")
        group = (expected or forbidden).rpartition("/")[0]
        key, evidence = identity(row["product_id"]), training_evidence_key(row)
        if key in excluded_ids or evidence in excluded_evidence or group in groups:
            raise ValueError("The independent role constraints reused an article or working family")
        excluded_ids.add(key)
        excluded_evidence.add(evidence)
        groups.add(group)
        result.append({**row, "expected": expected, "group": group,
                       "kind": "role_boundary_exact" if expected else "role_boundary_forbidden",
                       "scope_evidence": "role only" if expected is None else "exact sold item",
                       "source_cue": registered["cue"], "rationale": registered["rationale"],
                       "forbidden_reference": forbidden})
    return result


def freeze_fixtures(config, catalog):
    weighted, lexical = WeightedIndex(catalog, terms), ProductSearch(catalog)
    roles = RoleRetrieval(catalog, lexical, "role_chars")
    cases = []
    for row in rows(config["boundary"]):
        path = row["chosen_leaf"]
        if (not row["cues_preserved"] or path not in catalog.leaves
                or path.rpartition("/")[0] != row["group"]):
            raise ValueError("A synthetic boundary fixture has no verified catalog role")
        views = menu_views(weighted, row, terms, evidence_terms)
        menu = candidate_menus(row, views, lexical, roles, product_fields)["fused_eight"]
        exact, forbidden = (None, path) if row["required"] else (path, None)
        cases.append({**row, "menu": menu, "expected": exact, "forbidden_reference": forbidden})
    return cases


def evaluate(config, profile, catalog, recipe):
    model = SoldSubjectEvidence(catalog, terms)
    instruction = (ROOT / config["prompt"]).read_text()
    cases = registered_cases(config, profile, catalog, recipe, instruction, model)
    results, changes = Counter(), []
    for name, descriptor in config["cohorts"].items():
        registered = {row["id"]: row for row in rows(read_json(ROOT / descriptor)["panel"])}
        pairs, changed = compare(name, descriptor, [case for case in cases if case["cohort"] == name])
        for before, after in pairs:
            row = registered[before["id"]]
            old, new = before["prediction"], after["prediction"]
            forbidden, expected = row["forbidden_reference"], row["expected"]
            known_wrong = bool(old and old == forbidden)
            known_exact = bool(old and old == expected)
            results.update({
                "pairs": 1, "forbidden_reference_constraints": bool(forbidden), "exact_references": bool(expected),
                "exact_path_offered": expected in row["menu"], "forbidden_path_offered": forbidden in row["menu"],
                "issued_known_wrong_reference": known_wrong, "referred_known_wrong_reference": known_wrong and not new,
                "issued_exact": known_exact, "preserved_exact": known_exact and new == old,
                "referred_other_output": old != new and not (known_wrong or known_exact),
            })
        changes.extend({
            **entry,
            "verified_forbidden_reference": registered[entry["id"]]["forbidden_reference"],
            "sold_item": registered[entry["id"]]["expected"],
        } for entry in changed)
    return results, changes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    began = monotonic()
    _, recipe, catalog, _, _, profile = load_reference("cpu")
    output = FOLDER / f"{config['id']}.json"
    if config["operation"] in {"freeze", "freeze_fixtures"}:
        cases = freeze(config, catalog) if config["operation"] == "freeze" else freeze_fixtures(config, catalog)
        count = len(cases)
        payload = {"panel": persist(output.with_suffix(".jsonl.gz"), cases),
                   "groups": len({case["group"] for case in cases}),
                   "formats": Counter(case["format"] for case in cases),
                   "languages": Counter(case["fixture_language"] for case in cases),
                   "forbidden_references": sum(bool(case["forbidden_reference"]) for case in cases),
                   "forbidden_offered": sum(case["forbidden_reference"] in case["menu"] for case in cases),
                   "exact_sold_items": sum(bool(case["expected"]) for case in cases),
                   "exact_offered": sum(case["expected"] in case["menu"] for case in cases),
                   "training_eligible": False}
    elif config["operation"] == "evaluate":
        if profile is None or profile.identifier != config["profile_id"]:
            raise ValueError("The live CPU reference changed since registering the role comparison")
        counts, changes = evaluate(config, profile, catalog, recipe)
        count = counts["pairs"]
        payload = {"measurements": counts, "changes": changes}
    else:
        raise ValueError("Unknown role-constraint operation")
    write_json(output, {**payload, "catalog": catalog.version, "seconds": monotonic() - began,
                        "new_model_forwards": 0})
    update_current(phase="Verified separately identified source roles and named catalogue references",
                   hill_metrics={"independent source role groups": count}, device="cpu",
                   provenance={"path": output.relative_to(ROOT).as_posix(),"sha256": digest(output)})


if __name__ == "__main__":
    main()
