"""Compare composed explicit evidence rules on fingerprinted model outcomes."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys
from time import monotonic

from baseline import summarize
from breadth_retrieval import normalized_rows
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_catalog_abstention_audit import normalize_named_title
from hill_catalog_coverage_inventory import source_rows
from hill_evaluate import paired_measures
from hill_hierarchy_material_conflict_replay import title_material_conflict
from hill_material_context import incompatible_supplied_materials, project_separate_variant
from hill_model import assert_inputs
from hill_same_caption_hierarchy_replay import qualified_path, same_caption_alternative
from hill_typed_caption_review import review_reason
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.assortment_fields import AssortmentFields
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.catalog_evidence import literal
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.catalog_order_conflict import incompatible_ordered_variants
from teacher import FOLDER, RELEASE, update_current


def decide(case, outcome, catalog, matcher):
    prediction = outcome["prediction"]
    if prediction is None:
        return prediction, None
    text, menu, locale = case["evidence"], outcome["menu"], outcome["choice_locale"]
    if incompatible_ordered_variants(text, matcher.agreement):
        return None, "conflicting ordered variants"
    if incompatible_supplied_materials(text, menu, catalog, locale):
        return None, "conflicting supplied material fields"
    normalized = normalize_named_title(text, locale)
    original = qualified_path(text, matcher)
    qualified = qualified_path(normalized, matcher)
    if original and original != qualified:
        qualified = None
    prepared = {**case, "menu": menu, "qualified_hierarchy": qualified, "language": locale, "prediction": prediction,
                "choice_locale": locale}
    if title_material_conflict(prepared, catalog):
        return None, "material contradicts exact sold title"
    if reason := review_reason(prepared, outcome, catalog, matcher.names, matcher.descriptions):
        return None, reason
    alternative = same_caption_alternative({**prepared, "evidence": normalized}, catalog, matcher) if qualified else None
    if alternative:
        return alternative, "corroborated same-caption scope"
    return prediction, None


def compare(cohort, catalog, matcher):
    cases = {case["id"]: case for case in normalized_rows(cohort["panel"])}
    counts, changes, pairs = Counter(), [], []
    seen = set()
    for item in source_rows(cohort["trace"]):
        original = item["reference"]
        key = original["id"]
        case = cases[key]
        cue_evidence = case.get("original_evidence", case["evidence"]) if cohort.get("use_original_evidence") else case["evidence"]
        menu = case[cohort.get("reference_menu_field", "menu")]
        if (key in seen or item["evidence"] != case["evidence"] or original["menu"] != menu or
                any(case[field] != original[field] for field in ("group", "expected", "language", "format"))):
            raise ValueError("The cohort is not an exact match for the original model evidence")
        seen.add(key)
        locale = item["choice_locale"]
        projected = project_separate_variant(case["evidence"], menu, catalog, locale)
        candidate = original
        if projected != case["evidence"]:
            counts["matched separate-variant scope"] += 1
            if (cohort.get("use_recorded_projection") and item.get("challenger_evidence") == projected
                    and item["candidate"]["menu"] == menu):
                candidate = item["candidate"]
                counts["verified projected model outcome used"] += 1
            else:
                counts["no recorded projected outcome"] += 1
        decision, reason = decide({**case, "evidence": cue_evidence}, {**candidate, "choice_locale": locale},
                                  catalog, matcher)
        if decision and decision not in menu:
            raise ValueError("The composed policies issued a path outside the frozen choices")
        revised = {**candidate, "prediction": decision}
        pairs.append((original, revised))
        if reason:
            counts[reason] += 1
        if original["prediction"] != decision:
            changes.append({"id": key, "group": case["group"], "expected": case["expected"],
                            "original": original["prediction"], "revised": decision,
                            "reason": reason or "verified separately offered variant projection",
                            "evidence": cue_evidence})
    if seen != cases.keys():
        raise ValueError("The composed comparison requires all reference outcomes")
    return {"baseline": summarize(a for a, _ in pairs), "challenger": summarize(b for _, b in pairs),
            "paired": paired_measures(pairs), "groups": len({case["group"] for case in cases.values()}),
            "trigger_counts": counts, "changes": changes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog
    from runtime.product_names import DESCRIPTION_FIELDS, TITLE_FIELDS

    catalog = Catalog(ROOT / config["current_catalog"])
    matcher = AssortmentFields(catalog, TITLE_FIELDS, DESCRIPTION_FIELDS)
    cohorts = {name: compare(cohort, catalog, matcher) for name, cohort in config["cohorts"].items()}
    path = FOLDER / f"{config['id']}.json"
    write_json(path, {"catalog": catalog.version, "cohorts": cohorts, "new_model_forwards": 0,
                      "seconds": monotonic() - started})
    update_current(phase=f"Compared composed evidence rules on {len(cohorts)} exact model-outcome cohorts",
                   hill_metrics={name:len(result["changes"]) for name,result in cohorts.items()},
                   provenance={"path":path.relative_to(ROOT).as_posix(),"sha256":digest(path)},device="cpu")


if __name__ == "__main__":
    main()
