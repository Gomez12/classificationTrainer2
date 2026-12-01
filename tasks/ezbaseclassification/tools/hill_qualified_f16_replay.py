"""Replay a conservative top-choice recovery on explicit catalog-shaped evidence."""

import argparse
from collections import Counter
from pathlib import Path
from time import monotonic

from breadth_datasets import WORDS
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_confidence_fit import rows
from hill_confidence_measure import load_reference
from hill_evaluate import paired_measures
from hill_model import assert_inputs, bounded_stop
from hill_same_caption_hierarchy_replay import qualified_path
from hill_teacher_archive_error_analysis import raw_choice
from hill_teacher_archive_replay import metrics
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.assortment_fields import AssortmentFields
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.catalog_evidence import literal
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.supplied_fields import ORDER_FIELDS
from teacher import FOLDER, PROGRESS, update_current

from runtime.product_names import DESCRIPTION_FIELDS, TITLE_FIELDS


NEUTRAL = {literal(values[4]) for values in WORDS.values()}


def guarded_top_choice(evidence, decision, matcher):
    if decision["prediction"] or (decision["reason"] or {}).get("Code") != "ambiguous_product":
        return decision["prediction"]
    allowed = matcher.names | matcher.levels.keys() | matcher.agreement.signature_fields.keys() | ORDER_FIELDS
    for segment in evidence.split(" | "):
        field, separator, value = segment.partition(": ")
        name = literal(field)
        if not separator or not value:
            return None
        if name in matcher.descriptions and literal(value).rstrip(".") in NEUTRAL:
            continue
        if name not in allowed:
            return None
    candidate = raw_choice(decision)
    if candidate is not None and candidate == qualified_path(evidence, matcher):
        return candidate
    return None


def cohort_decisions(cohort, matcher, stop):
    articles = {case["id"]: case for case in rows(cohort["panel"])}
    checked = set()
    before, after = [], []
    changes = []
    for descriptor in cohort["decisions"]:
        for recovered in rows(descriptor["trace"]):
            decision = recovered[descriptor["arm"]] if "arm" in descriptor else recovered
            case = articles[decision["id"]]
            if decision["id"] in checked or any(case[key] != decision[key] for key in ("group", "expected", "format", "language")):
                raise ValueError(f"Repeated or mismatched article: {decision['id']}")
            if monotonic() >= stop:
                raise TimeoutError("The fixed review replay could not finish")
            checked.add(decision["id"])
            predicted = guarded_top_choice(case["evidence"], decision, matcher)
            before.append(decision)
            after.append({**decision, "prediction": predicted})
            change = predicted != decision["prediction"]
            if change:
                changes.append({"id": decision["id"], "group": decision["group"],
                                "expected": decision["expected"], "candidate": predicted,
                                "menu": decision["menu"], "evidence": case["evidence"],
                                "language": decision["fixture_language"], "format": decision["format"]})
    if len(checked) != cohort["expected_pairs"]:
        raise ValueError("A cohort omits expected decisions")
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
        raise ValueError("The cached review decisions use a different preview")
    matcher = AssortmentFields(catalog, TITLE_FIELDS, DESCRIPTION_FIELDS)
    report = {}
    for name, cohort in config["cohorts"].items():
        before, after, changed = cohort_decisions(cohort, matcher, stop)
        report[name] = {"pairs": len(before), "scores": {"baseline": metrics(before), "guarded": metrics(after)},
                        "paired": paired_measures(zip(before, after, strict=True)),
                        "changes_by_language": Counter(row["language"] for row in changed),
                        "changed_families": len({row["group"] for row in changed}),
                        "changed_decisions": persist(FOLDER / f"{config['id']}-{name}-changes.jsonl.gz", changed),
                        "examples": changed[:8]}
    output = FOLDER / f"{config['id']}.json"
    seconds = monotonic() - begun
    count = sum(item["pairs"] for item in report.values())
    write_json(output, {"backend": "cached f16-metal", "pairs": count, "cohorts": report, "seconds": seconds,
                        "pairs_per_minute": count * 60 / seconds, "new_model_forwards": 0})
    update_current(phase=f"Compared conservative top-choice recovery on {count} saved F16 decisions",
                   device="cpu", scores={key: item["scores"] for key, item in report.items()},
                   hill_metrics={"paired cases": count, "pairs per minute": count * 60 / seconds},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)})


if __name__ == "__main__":
    main()
