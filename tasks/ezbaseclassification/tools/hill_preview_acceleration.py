"""Measure an opt-in grouped scorer for the signed preview without changing the CLI."""

import argparse
from collections import Counter
from dataclasses import replace
from math import isfinite
import os
from pathlib import Path
from platform import system
from time import monotonic

from baseline import LETTERS, prompt, summarize
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_catalog_batch_parity import grouped_scores
from hill_confidence_archive import reference_key
from hill_confidence_fit import rows
from hill_confidence_measure import ScoreRecordingClassifier, load_reference
from hill_model import assert_inputs, bounded_stop
from teacher import FOLDER, PROGRESS, update_current

from runtime.ingest import Product


def requires_single(scores, margins, guard):
    if not all(isfinite(value) for value in scores.values()):
        return True
    winner, second = sorted(scores, key=scores.get, reverse=True)[:2]
    gap = scores[winner] - scores[second]
    limit = margins["first"] if winner == "A" else margins["later"]
    return gap <= guard or (winner != "X" and abs(gap - limit) <= guard)


def measure_groups(classifier, cases, width, guard):
    margins = classifier.recipe["rank_margins"]
    aliases = classifier.recipe["catalog_option_aliases_for_unknown_language"]
    counters = Counter()
    for offset in range(0, len(cases), width):
        cohort = cases[offset:offset + width]
        prepared = []
        classifier.score_cache = {}
        if classifier.model is None:
            classifier.warm()
        for row in cohort:
            if not row["menu"] or row.get("reason"):
                continue
            product = Product(row.get("source", "<frozen article>"), row.get("location", row["id"]),
                              row.get("product_id", row["id"]), row.get("supplier_id"), row["evidence"],
                              row["language"], row.get("reason"))
            if (product.language == "und" and classifier.choice_locale
                    and classifier.choice_locale.match(product.evidence) == classifier.typed_locale):
                product = replace(product, language=classifier.typed_locale)
            messages = prompt(product, classifier.catalog, row["menu"], classifier.instructions,
                              unknown_choice_locales=aliases)
            key = reference_key(classifier.base_reference["revision"], classifier.recipe["checkpoint"]["files"],
                                messages, row["menu"], margins)
            prepared.append((key, classifier.model.encode(messages), len(row["menu"])))
        if prepared:
            options, elapsed = grouped_scores(classifier.model, [data for _, data, _ in prepared])
            counters["grouped_forwards"] += 1
            counters["grouped_forward_seconds"] += elapsed
            for (key, _, size), values in zip(prepared, options, strict=True):
                scores = {symbol: values[symbol] for symbol in LETTERS[:size] + "X"}
                if requires_single(scores, margins, guard):
                    counters["single_guards"] += 1
                else:
                    classifier.score_cache[key] = scores
        yield [classifier.measure(row) for row in cohort], counters


def comparisons(measured, reference):
    metrics = Counter()
    changed = []
    for observed in measured:
        original = reference[observed["id"]]
        for key in ("group", "expected", "menu", "reference_key"):
            if original[key] != observed[key]:
                raise ValueError(f"The paired comparison changed {key} for {observed['id']}")
        differences = [key for key in ("status", "prediction", "reason", "confidence", "answer")
                       if original[key] != observed[key]]
        metrics["pairs"] += 1
        metrics["reference_forward_seconds"] += original["seconds"]
        metrics.update(f"changed_{key}" for key in differences)
        if differences:
            changed.append({"id": observed["id"], "expected": observed["expected"],
                            "before": {key: original[key] for key in differences},
                            "after": {key: observed[key] for key in differences}})
    return dict(metrics), changed[:20]


def macos_peak_memory():
    if system() == "Darwin":
        from resource import RUSAGE_SELF, getrusage
        return getrusage(RUSAGE_SELF).ru_maxrss
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    config = read_json(parser.parse_args().config)
    started = monotonic()
    assert_inputs(config)
    progress = read_json(PROGRESS)
    stop = bounded_stop(started, config, progress, reserve=20)
    width = config["batch_width"]
    guard = config["single_guard"]
    if not 1 <= width <= 8 or guard < 0:
        raise ValueError("Batch width and single-score guard are out of range")
    # This qualification uses the signed Float32 CPU profile on every host.
    os.environ.setdefault("HF_MODULES_CACHE", str(ROOT / ".artifacts/ezbaseclassification/web-test/transformers-modules"))
    meta, recipe, catalog, adapter, typed_locale, profile = load_reference("cpu")
    if (catalog.version != config["catalog"] or recipe["checkpoint"] != config["adapter"]
            or profile is None or profile.identifier != config["confidence_profile"]):
        raise ValueError("The loaded preview differs from the frozen experiment reference")
    classifier = ScoreRecordingClassifier(meta, recipe, catalog, adapter, typed_locale, profile, "cpu")
    if classifier.base_reference != progress["model"]:
        raise ValueError("The preview loaded a different base model")
    cases = rows(config["panel"])
    reference = {}
    if baseline := config.get("comparison"):
        reference = {row["id"]: row for row in rows(baseline)}
        if {row["id"] for row in cases} - reference.keys():
            raise ValueError("The comparison trace does not cover this panel")
    if ids := config.get("case_ids"):
        frozen = {row["id"]: row for row in cases}
        cases = [frozen[case_id] for case_id in ids]
    if not cases or len({row["id"] for row in cases}) != len(cases):
        raise ValueError("The measured panel must contain unique frozen cases")
    measured = []
    counters = {}
    batches = measure_groups(classifier, cases, width, guard)
    while len(measured) < len(cases):
        if monotonic() >= stop:
            raise TimeoutError(f"Measured {len(measured)} of {len(cases)} before the model budget expired")
        batch, counters = next(batches)
        measured.extend(batch)
        if len(measured) % 40 == 0:
            update_current(phase=f"Scored {len(measured)} of {len(cases)} frozen cases",
                           hill_metrics=summarize(measured), device="cpu")
    if any((row["confidence"] is not None) != (row["status"] == "classified") for row in measured):
        raise ValueError("The measured output omitted confidence or assigned it to a review")
    output = FOLDER / f"{config['id']}.json"
    paired, changes = comparisons(measured, reference) if reference else ({}, [])
    report = {
        "catalog": catalog.version, "panel": config["panel"],
        "accepted": persist(output.with_suffix(".jsonl.gz"), measured),
        "decision_metrics": summarize(measured),
        "backend": "pytorch-cpu-float32-grouped", "batch_width": width, "single_guard": guard,
        **counters, "single_forwards": classifier.new_model_forwards, "grouped_cases": classifier.score_cache_hits,
        "forward_seconds": counters.get("grouped_forward_seconds", 0) + sum(row["seconds"] for row in measured),
        "confidence_profile": profile.identifier, "paired": paired, "changes": changes,
        "peak_rss_bytes_on_macos": macos_peak_memory(),
        "seconds": monotonic() - started,
    }
    write_json(output, report)
    update_current(phase=f"Measured all {len(measured)} frozen cases through the preview policy",
                   hill_metrics={**report["decision_metrics"], **paired, "forward seconds": report["forward_seconds"],
                                 "total seconds": report["seconds"]},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
