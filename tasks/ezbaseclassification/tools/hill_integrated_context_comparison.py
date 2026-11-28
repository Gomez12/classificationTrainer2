"""Replay confirmed scoped context checks against exactly matched model outcomes."""

import argparse
from collections import Counter
from pathlib import Path
import sys
from time import monotonic

from baseline import summarize
from breadth_retrieval import normalized_rows
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_catalog_coverage_inventory import source_rows
from hill_compose_confirmed_context import decide
from hill_evaluate import paired_measures
from hill_explicit_reference_projection import excluded_caption_projection
from hill_join_explicit_reference_results import indexed_scores
from hill_known_path_omission_replay import corroborated
from hill_material_context import project_separate_variant
from hill_model import assert_inputs
from hill_separate_variant_choice_replay import corroborated_options
from hill_unselected_variant_replay import alternatives, caption_index
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.assortment_fields import AssortmentFields
from teacher import FOLDER, RELEASE, update_current


def checked_projection(case, original, locale, item, text):
    if (item["evidence"] != case["evidence"] or item["reference"] != original or item["choice_locale"] != locale or
            item.get("challenger_evidence", item["evidence"]) != text or item["candidate"]["menu"] != original["menu"] or
            any(item["candidate"][field] != original[field] for field in ("id", "group", "expected", "language", "format"))):
        raise ValueError("The stored projection uses a different comparison context")
    return item["candidate"]


def projected_outcome(case, original, locale, record, catalog, matcher, counts):
    text, menu = case["evidence"], original["menu"]
    excluded, supported = excluded_caption_projection(text, menu, catalog, matcher.agreement)
    material = project_separate_variant(text, menu, catalog, locale)
    if excluded != text and material != text:
        counts["overlapping projections not scored"] += 1
        return original, None
    if record is None:
        counts["unscored evidence projection"] += excluded != text or material != text
        return original, None
    if supported:
        stage = "ignored explicitly excluded catalog sibling"
        candidate = checked_projection(case, original, locale, record, excluded)
        accepts = candidate["prediction"] == supported or (not candidate["prediction"] and original["prediction"] != supported)
    elif material != text:
        stage = "ignored separately offered physical material"
        candidate = checked_projection(case, original, locale, record, material)
        paths = corroborated_options(text, menu, catalog, locale)
        selected, previous = candidate["prediction"], original["prediction"]
        if selected and selected != previous:
            accepts = len(paths) == 1 and selected in paths
        elif not selected:
            accepts = len(paths) != 1 or previous not in paths
        else:
            accepts = True
    else:
        raise ValueError("A stored projected score has no matching source cue")
    counts[f"scored projection: {stage}"] += 1
    counts["retained original after projection"] += not accepts
    return (candidate, stage) if accepts else (original, None)


def comparison(spec, catalog, matcher, captions):
    cases = {row["id"]: row for panel in spec["panels"] for row in normalized_rows(panel)}
    if len(cases) != sum(panel["records"] for panel in spec["panels"]):
        raise ValueError("The comparison repeats identities within a cohort")
    projections = indexed_scores(spec.get("projections", ()))
    issued, seen, used, examples = [], set(), set(), []
    counts = Counter()
    allowed = set(catalog.leaves)
    for trace in spec["traces"]:
        for outcome in source_rows(trace):
            original = outcome[spec.get("arm", "reference")]
            key, locale = original["id"], outcome["choice_locale"]
            case = cases[key]
            menu, text = original["menu"], case["evidence"]
            if (key in seen or outcome["evidence"] != text or case["menu"] != menu or set(menu) - allowed or
                    any(case[field] != original[field] for field in ("group", "expected", "language", "format"))):
                raise ValueError("The archived decision does not match its original case evidence")
            seen.add(key)
            record = projections.get(key)
            if spec.get("inline_projection") and outcome.get("challenger_evidence", text) != text:
                record = outcome
            after, reason = projected_outcome(case, original, locale, record, catalog, matcher, counts)
            if key in projections:
                used.add(key)
            known = corroborated(text, locale, matcher)
            if alternatives(text, matcher.names, matcher.descriptions, captions):
                prediction, reason = None, "explicitly unselected variant with qualified alternatives"
            elif known and known not in menu:
                prediction, reason = None, "corroborated sold path omitted from menu"
            else:
                prediction, terminal_reason = decide(case, {**after, "choice_locale": locale}, catalog, matcher)
                reason = terminal_reason or reason
            if prediction and prediction not in menu:
                raise ValueError("The integrated policy selected a valid path outside the frozen menu")
            if reason:
                counts[f"decision reason: {reason}"] += 1
            if original["prediction"] != prediction and len(examples) < 24:
                examples.append({"id": key, "expected": case["expected"], "reference": original["prediction"],
                                 "decision": prediction, "evidence": text, "reason": reason})
            issued.append((original, {**after, "prediction": prediction}))
    if seen != cases.keys() or used != projections.keys():
        raise ValueError("Some frozen cases or projections are missing their matched decisions")
    return {"groups": len({row["group"] for row in cases.values()}), "baseline": summarize(a for a, _ in issued),
            "challenger": summarize(b for _, b in issued), "paired": paired_measures(issued),
            "counts": counts, "examples": examples}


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
    captions = caption_index(catalog)
    cohorts = {name: comparison(spec, catalog, matcher, captions) for name, spec in config["cohorts"].items()}
    output = FOLDER / f"{config['id']}.json"
    write_json(output, {"catalog": catalog.version, "cohorts": cohorts, "new_model_forwards": 0,
                        "seconds": monotonic() - started})
    update_current(phase=f"Checked the combined context policies on {len(cohorts)} archived cohorts",
                   hill_metrics={name: value["baseline"]["records"] for name, value in cohorts.items()},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
