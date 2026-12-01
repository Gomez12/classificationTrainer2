"""Replay confirmed material contradictions over fingerprint-matched F16 decisions."""

import argparse
from pathlib import Path
from time import monotonic

from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_confidence_fit import rows
from hill_confidence_measure import load_reference
from hill_evaluate import paired_measures
from hill_hierarchy_material_conflict_replay import title_material_conflict
from hill_material_context import incompatible_supplied_materials
from hill_model import assert_inputs, bounded_stop
from hill_same_caption_hierarchy_replay import qualified_path
from hill_teacher_archive_replay import metrics
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.assortment_fields import AssortmentFields
from teacher import FOLDER, PROGRESS, update_current

from runtime.product_names import DESCRIPTION_FIELDS, TITLE_FIELDS


def check_cohort(cohort, catalog, matcher, stop):
    source = {case["id"]: case for case in rows(cohort["panel"])}
    checked = set()
    before, after, changes = [], [], []
    for descriptor in cohort["decisions"]:
        for item in rows(descriptor["trace"]):
            decision = item[descriptor["arm"]] if "arm" in descriptor else item
            case = source[decision["id"]]
            fields = ("group", "expected", "language", "fixture_language", "format")
            if case["id"] in checked or any(case[key] != decision[key] for key in fields):
                raise ValueError(f"Duplicate or mismatched F16 decision: {case['id']}")
            if monotonic() >= stop:
                raise TimeoutError("The fixed material replay could not finish")
            checked.add(case["id"])
            prediction = decision["prediction"]
            if prediction:
                evidence, menu, locale = case["evidence"], decision["menu"], case["fixture_language"]
                qualified = qualified_path(evidence, matcher)
                conflict = title_material_conflict({**case, "language": locale, "menu": menu,
                                                    "qualified_hierarchy": qualified}, catalog)
                if conflict is None and incompatible_supplied_materials(evidence, menu, catalog, locale):
                    conflict = {"conflicting_fields": "two distinct supplied materials in the same offered family"}
                if conflict:
                    changes.append({"id": case["id"], "group": case["group"], "expected": case["expected"],
                                    "baseline": prediction, "evidence": evidence, "conflict": conflict})
                    prediction = None
            before.append(decision)
            after.append({**decision, "prediction": prediction})
    if len(checked) != cohort["expected_pairs"]:
        raise ValueError("The frozen material replay cohort is incomplete")
    return before, after, changes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    begun = monotonic()
    stop = bounded_stop(begun, config, read_json(PROGRESS), reserve=20)
    _, recipe, catalog, _, locale, profile = load_reference("cpu")
    if (catalog.version != config["catalog"] or recipe["checkpoint"] != config["adapter"]
            or recipe["rank_margins"] != config["rank_margins"] or locale != config["typed_choice_locale"]
            or profile is None or profile.identifier != config["confidence_profile"]):
        raise ValueError("The replay changed the pinned preview")
    matcher = AssortmentFields(catalog, TITLE_FIELDS, DESCRIPTION_FIELDS)
    results = {}
    for name, cohort in config["cohorts"].items():
        before, after, changes = check_cohort(cohort, catalog, matcher, stop)
        results[name] = {"pairs": len(before), "scores": {"baseline": metrics(before), "guarded": metrics(after)},
                         "paired": paired_measures(zip(before, after, strict=True)),
                         "changes": persist(FOLDER / f"{config['id']}-{name}-changes.jsonl.gz", changes),
                         "examples": changes[:8]}
    output = FOLDER / f"{config['id']}.json"
    seconds = monotonic() - begun
    count = sum(item["pairs"] for item in results.values())
    write_json(output, {"backend": "cached f16-metal", "pairs": count, "cohorts": results, "seconds": seconds,
                        "pairs_per_minute": count * 60 / seconds, "new_model_forwards": 0})
    update_current(phase=f"Checked {count:,} cached F16 decisions for corroborated material conflicts",
                   device="cpu", scores={key: item["scores"] for key, item in results.items()},
                   hill_metrics={"paired cases": count, "pairs per minute": count * 60 / seconds},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)})


if __name__ == "__main__":
    main()
