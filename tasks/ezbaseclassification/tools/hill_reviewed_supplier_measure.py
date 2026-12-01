"""Measure the locked F16 preview on a frozen panel of reviewed supplier articles."""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path
from time import monotonic

from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_archive_supplied_item_trial import cached_scores, score_key
from hill_confidence_fit import rows
from hill_confidence_measure import load_reference
from hill_model import assert_inputs, bounded_stop
from hill_teacher_archive_error_analysis import classify_error
from hill_teacher_archive_replay import current_menu, metrics, replay_classifier
from teacher import FOLDER, PROGRESS, update_current


def load_classifier(config, progress):
    reference = load_reference("cpu")
    _, recipe, catalog, _, locale, profile = reference
    if (catalog.version != config["catalog"] or recipe["checkpoint"] != config["adapter"]
            or recipe["rank_margins"] != config["rank_margins"] or locale != config["typed_choice_locale"]
            or profile is None or profile.identifier != config["confidence_profile"]):
        raise ValueError("The reviewed supplier trial uses a different preview")
    classifier, device, _ = replay_classifier(config, reference, "f16-metal")
    if classifier.base_reference != progress["model"]:
        raise ValueError("The reviewed supplier trial loaded a different base revision")
    return classifier, device


def measure_reference(classifier, case, cache):
    menu = current_menu(classifier, case)
    if prior := cache.get(case["id"]):
        fields = ("group", "expected", "language", "fixture_language", "format", "kind")
        if any(prior[field] != case[field] for field in fields):
            raise ValueError(f"Cached score belongs to different reviewed evidence: {case['id']}")
        if prior["menu"] == menu and prior["reference_key"] == score_key(classifier, case, menu):
            return prior, True
    return classifier.measure({**case, "menu": menu}), False


def failure_detail(row):
    category = classify_error(row)
    if category != "exact option absent":
        return category
    family = row["expected"].rpartition("/")[0]
    if any(path.rpartition("/")[0] == family for path in row["menu"]):
        return "exact option absent, family offered"
    return "exact option absent, family absent"


def summarize_failures(measured):
    failures = Counter()
    by_format = defaultdict(Counter)
    for row in measured:
        if failure := failure_detail(row):
            failures[failure] += 1
            by_format[row["format"]][failure] += 1
    return failures, by_format


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    begun = monotonic()
    progress = read_json(PROGRESS)
    stop = bounded_stop(begun, config, progress, reserve=30)
    cases = rows(config["panel"])
    cache = cached_scores(config)
    classifier, device = load_classifier(config, progress)
    measured = []
    reused = 0
    forwards = 0
    with ExitStack() as resources:
        classifier.warm()
        resources.callback(classifier.model.close)
        for case in cases:
            if monotonic() >= stop:
                break
            result, reused_reference = measure_reference(classifier, case, cache)
            measured.append(result)
            reused += reused_reference
            forwards += not reused_reference and result["reference_key"] is not None
            if len(measured) % 40 == 0:
                update_current(phase=f"Scored {len(measured)} of {len(cases)} reviewed supplier articles",
                               device=device, hill_metrics={"paired cases": len(measured), "reused decisions": reused})
    if not measured:
        raise TimeoutError("No reviewed supplier comparisons finished")
    output = FOLDER / f"{config['id']}.json"
    seconds = monotonic() - begun
    failures, by_format = summarize_failures(measured)
    report = {"catalog": classifier.catalog.version, "backend": device, "panel": config["panel"],
              "paired": len(measured), "target": len(cases), "reused_decisions": reused,
              "model_forwards": forwards, "seconds": seconds,
              "pairs_per_minute": len(measured) * 60 / seconds,
              "accepted": persist(output.with_suffix(".jsonl.gz"), measured),
              "scores": metrics(measured), "errors": failures, "errors_by_format": by_format}
    write_json(output, report)
    update_current(phase=f"Compared {len(measured)} original articles with reviewed supplier labels",
                   device=device, scores={"Reviewed original suppliers": {"Locked F16 preview": report["scores"]}},
                   hill_metrics={"paired cases": len(measured), "pairs per minute": report["pairs_per_minute"]},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)})


if __name__ == "__main__":
    main()
