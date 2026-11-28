"""Freeze supplemental cases for paths absent from their archived candidate list."""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys
from time import monotonic

from breadth_retrieval import WeightedIndex, normalized_rows, query_weights
from catalog_coverage import CatalogPaths, LOCALIZED
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_catalog_evidence_audit import canonical_evidence
from hill_model import assert_inputs, bounded_stop
from hill_native_retrieval import merge_menu
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.catalog_evidence import CaptionAgreement
from teacher import FOLDER, PROGRESS, RELEASE, update_current


def offer_corroborated_option(evidence, menu, agreement):
    leaf = agreement.inspect(evidence).corroborated
    if leaf is None or leaf in menu:
        return menu
    return [leaf, *menu[:7]]


def make_case(catalog, paths, agreement, index, row, ordinal, terms, evidence_terms):
    leaf = row["path"]
    locales = tuple(catalog.languages)
    locale = locales[ordinal % len(locales)]
    title, translated = canonical_evidence(leaf, locale, paths)
    evidence = title if agreement.inspect(title).corroborated == leaf else " | ".join([title, *translated])
    if agreement.inspect(evidence).corroborated != leaf:
        raise ValueError(f"The supplemental evidence does not uniquely support {leaf}")
    _, ranked = index.retrieve(evidence_terms(evidence), locale)
    weighted = index.weighted(query_weights(evidence, terms), locale)
    baseline = merge_menu(ranked[:4], weighted, ranked)
    updated = offer_corroborated_option(evidence, baseline, agreement)
    if leaf not in updated or len(updated) > 8 or len(set(updated)) != len(updated):
        raise ValueError(f"The verified exact item is missing among the supplemental choices for {leaf}")
    exposure = "independent original" if row["independent_model"] else "fitted original"
    return {"id": f"supplemental-offer-{leaf.rsplit('/', 1)[-1]}", "group": leaf.rpartition("/")[0],
            "expected": leaf, "kind": "exact", "format": "synthetic normalized supplier evidence",
            "language": locale, "fixture_language": locale, "scope_evidence": exposure, "evidence": evidence,
            "menu": baseline, "candidate_menu": updated, "catalog_language_signature": bool(evidence != title)}


def conflict_control(row, agreement, catalog):
    locale = row["fixture_language"]
    order_field = LOCALIZED[locale][2]
    original = catalog.labels(row["expected"], locale)[-1]
    other = next((catalog.labels(path, locale)[-1] for path in row["menu"]
                  if catalog.labels(path, locale)[-1].casefold() != original.casefold()), None)
    if other is None:
        return None
    evidence = f"{row['evidence']} | {order_field}: {other}"
    if agreement.inspect(evidence).corroborated or offer_corroborated_option(evidence, row["menu"], agreement) != row["menu"]:
        raise ValueError("A conflicting ordered item activated a corroborated catalog fallback")
    return {**row, "id": f"{row['id']}-conflict", "expected": None, "kind": "review", "evidence": evidence,
            "candidate_menu": row["menu"], "scope_evidence": "conflicting ordered versions"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    stop = bounded_stop(started, config, read_json(PROGRESS), reserve=20)
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog, terms
    from runtime.product_names import DESCRIPTION_FIELDS, TITLE_FIELDS
    from runtime.retrieval import evidence_terms

    catalog = Catalog(ROOT / config["current_catalog"])
    paths = CatalogPaths(catalog)
    agreement = CaptionAgreement(catalog, TITLE_FIELDS, DESCRIPTION_FIELDS)
    index = WeightedIndex(catalog, terms)
    ledger = list(normalized_rows(config["ledger"]))
    if len(ledger) != len(catalog.leaves) or {row["path"] for row in ledger} != set(catalog.leaves):
        raise ValueError("The direct measurements do not enumerate the verified catalog")
    missing = [row for row in ledger if not row["independent_model"].get("offered") and not row["diagnostic_model"].get("offered")]
    if any(not (row["independent_model"] or row["diagnostic_model"]) for row in missing):
        raise ValueError("The primary direct sweep still has unverified paths")
    cases = []
    for ordinal, row in enumerate(missing):
        if monotonic() >= stop:
            raise TimeoutError("The remaining shortlisted cases did not fit the bounded preparation")
        cases.append(make_case(catalog, paths, agreement, index, row, ordinal, terms, evidence_terms))
    ranked = sorted(cases, key=lambda row: sha256(f"{config['seed']}|{row['group']}".encode()).digest())
    reviewed = []
    groups = set()
    for candidate in ranked:
        if len(reviewed) >= config["control_count"]:
            break
        if candidate["group"] not in groups:
            control = conflict_control(candidate, agreement, catalog)
            if control:
                groups.add(candidate["group"])
                reviewed.append(control)
    if len(reviewed) != config["control_count"]:
        raise ValueError("Not enough catalog groups for the order-conflict controls")
    combined = cases + reviewed
    panel = persist(FOLDER / f"{config['id']}-evidence.jsonl.gz", combined)
    path = FOLDER / f"{config['id']}.json"
    report = {"catalog": catalog.version, "panel": panel, "prior_shortlist_omissions": len(cases),
              "primary_offered": len(ledger) - len(missing), "supplemental_baseline_offered": sum(row["expected"] in row["menu"] for row in cases),
              "supplemental_candidate_offered": sum(row["expected"] in row["candidate_menu"] for row in cases),
              "controls": len(reviewed), "families": len({row['group'] for row in cases}),
              "scopes": Counter(row["scope_evidence"] for row in combined), "seconds": monotonic() - started}
    write_json(path, report)
    update_current(phase=f"Prepared separate evidence for {len(cases)} paths missing from their original shortlist",
                   hill_metrics={"frozen exact paths": len(cases), "frozen controls": len(reviewed)}, device="cpu",
                   provenance={"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)})


if __name__ == "__main__":
    main()
