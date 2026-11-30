"""Compare a second evidence check for weak supplier classification decisions."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from time import monotonic

from baseline import summarize
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_archive_supplied_item_trial import score_key
from hill_confidence_fit import rows
from hill_confidence_measure import load_reference
from hill_evaluate import paired_measures
from hill_model import assert_inputs, bounded_stop, conversation
from hill_teacher_archive_replay import current_menu, replay_classifier
from teacher import FOLDER, PROGRESS, update_current

from runtime.ingest import Product


EVIDENCE_CHECK = (
    "Treat this as an evidence check. Require the supplied article text to support the defining distinction of the exact "
    "classification. A matching family or compatible product alone is insufficient. When the text gives no distinguishing "
    "attribute for the offered leaf, return X. Use all explicit supplied-item evidence, including technical fields."
)


def review(row, enabled):
    if not enabled or not row["prediction"]:
        return row
    return {**row, "status": "needs_review", "prediction": None, "confidence": None,
            "reason": {"Code": "ambiguous_product"}}


def measure(classifier, case, cached, limit):
    if cached is None:
        baseline = classifier.measure({**case, "menu": current_menu(classifier, case)})
    else:
        baseline = cached
        if any(case[key] != baseline[key] for key in ("group", "expected", "format", "language")):
            raise ValueError(f"The cached reference belongs to a different product: {case['id']}")
    checked = None
    confidence = baseline["confidence"]
    if baseline["prediction"] and confidence is not None and confidence < limit:
        menu = current_menu(classifier, case)
        if baseline["menu"] != menu or baseline["reference_key"] != score_key(classifier, case, menu):
            raise ValueError(f"The issued baseline's input fingerprint changed: {case['id']}")
        messages = conversation({**case, "language": baseline["choice_locale"]}, menu,
                                f"{classifier.instructions.rstrip()}\n\n{EVIDENCE_CHECK}", Product, classifier.catalog,
                                unknown_choice_locales=classifier.recipe["catalog_option_aliases_for_unknown_language"])
        scores, seconds = classifier.model.choose(messages, len(menu))
        checked = {"scores": scores, "seconds": seconds,
                   "review_gap": scores["X"] - max(value for key, value in scores.items() if key != "X")}
    return {"id": case["id"], "reference": baseline, "reused_reference": cached is not None,
            "second_check": checked}


def predictions(rows, rule):
    for row in rows:
        before, check = row["reference"], row["second_check"]
        if rule["type"] == "minimum_review_gap":
            enabled = check is not None and check["review_gap"] > rule["value"]
        elif rule["type"] == "minimum_profile_score":
            confidence = before["confidence"]
            enabled = confidence is not None and confidence < rule["value"]
        else:
            raise ValueError(f"Unknown evidence review policy: {rule['type']}")
        yield before, review(before, enabled)


def evaluate(records, rule):
    pairs = list(predictions(records, rule))
    changes = [
        {"id": base["id"], "expected": base["expected"], "previous_path": base["prediction"],
         "confidence": base["confidence"], "language": base["fixture_language"], "format": base["format"]}
        for base, revised in pairs if base["prediction"] != revised["prediction"]
    ]
    by_format = defaultdict(list)
    for before, after in pairs:
        by_format[before["format"]].append((before, after))
    return {"rule": rule, "baseline": summarize(a for a, _ in pairs),
            "challenger": summarize(b for _, b in pairs), "paired": paired_measures(pairs),
            "by_input_format": {key: paired_measures(values) for key, values in by_format.items()},
            "examples": changes[:16], "changed": len(changes)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    config = read_json(parser.parse_args().config)
    began = monotonic()
    assert_inputs(config)
    progress = read_json(PROGRESS)
    stop = bounded_stop(began, config, progress, reserve=33)
    reference = load_reference("cpu")
    _, recipe, catalog, _, locale, profile = reference
    if (catalog.version != config["catalog"] or recipe["checkpoint"] != config["adapter"]
            or recipe["rank_margins"] != config["rank_margins"] or locale != config["typed_choice_locale"]
            or profile is None or profile.identifier != config["confidence_profile"]):
        raise ValueError("The evidence check requires the locked F16 preview")
    classifier, device, _ = replay_classifier(config, reference, "f16-metal")
    if classifier.base_reference != progress["model"]:
        raise ValueError("The supplier trial loaded a different base revision")
    panel = rows(config["panel"])
    cached = {row["id"]: row["baseline"] for row in rows(config["cached_baseline"])} if config.get("cached_baseline") else {}
    data = []
    with ExitStack() as resources:
        classifier.warm()
        resources.callback(classifier.model.close)
        for case in panel:
            if monotonic() >= stop:
                break
            data.append(measure(classifier, case, cached.get(case["id"]), config["check_score_below"]))
            if len(data) % 60 == 0:
                update_current(phase=f"Compared {len(data)} of {len(panel)} supplier decisions", device=device)
    if not data:
        raise TimeoutError("The supplier evidence trial did not complete one comparison")
    output = FOLDER / f"{config['id']}.json"
    policies = {name: evaluate(data, rule) for name, rule in config["policies"].items()}
    seconds = monotonic() - began
    report = {
        "catalog": catalog.version, "device": device, "panel": config["panel"],
        "reviewed_articles": len(data), "completed": len(data) == len(panel),
        "second_model_forwards": sum(item["second_check"] is not None for item in data),
        "total_new_model_forwards": sum((item["second_check"] is not None)
                                        + (not item["reused_reference"] and item["reference"]["reference_key"] is not None)
                                        for item in data),
        "policies": policies, "seconds": seconds, "pairs_per_minute": len(data) * 60 / seconds,
        "trace": persist(output.with_suffix(".jsonl.gz"), data),
    }
    write_json(output, report)
    update_current(phase=f"Compared evidence checks on {len(data)} supplier articles", device=device,
                   hill_metrics={"paired articles": len(data), "new review forwards": report["second_model_forwards"],
                                 "pairs per minute": report["pairs_per_minute"]},
                   scores={"original supplier inputs": {"baseline": next(iter(policies.values()))["baseline"],
                                                        **{name: value["challenger"] for name, value in policies.items()}}},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)})


if __name__ == "__main__":
    main()
