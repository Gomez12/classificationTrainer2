"""Compare original supplier evidence with a verified companion article view."""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path
from time import monotonic

from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from golden_input_scope import COMPATIBILITY
from hill_archive_supplied_item_trial import cached_scores
from hill_confidence_fit import rows
from hill_evaluate import paired_measures
from hill_model import assert_inputs, bounded_stop
from hill_reviewed_supplier_measure import load_classifier, measure_reference
from hill_teacher_archive_replay import current_menu, metrics
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.catalog_evidence import CaptionAgreement, literal
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.confidence_context import contains_caption
from teacher import FOLDER, PROGRESS, update_current

from runtime.catalog import terms
from runtime.product_names import DESCRIPTION_FIELDS, TITLE_FIELDS
from runtime.role_retrieval import product_fields


def corroborates_caption(case, prediction, catalog, captions):
    title, description, _ = product_fields(case["evidence"])
    owning_text = [f" {' '.join(terms(COMPATIBILITY.split(value, maxsplit=1)[0]))} "
                   for value in (title, description)]
    return any(captions.items[literal(label)] == {prediction}
               and any(contains_caption(text, " ".join(terms(label))) for text in owning_text)
               for label in catalog.nodes[prediction].values() if label)


def compare(original, companion, supported, score_limit):
    if not supported or (original["prediction"] and original["confidence"] > score_limit):
        return original
    return companion


def paired_results(items):
    arms = ("original", "companion", "corroborated_companion")
    return {
        "scores": {arm: metrics([item[arm] for item in items]) for arm in arms},
        "paired": {arm: paired_measures((item["original"], item[arm]) for item in items) for arm in arms[1:]},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    started = monotonic()
    progress = read_json(PROGRESS)
    stop = bounded_stop(started, config, progress, reserve=30)
    classifier, device = load_classifier(config, progress)
    captions = CaptionAgreement(classifier.catalog, TITLE_FIELDS, DESCRIPTION_FIELDS)
    measured, by_format = [], defaultdict(list)
    counts = Counter()
    results = {}
    with ExitStack() as resources:
        classifier.warm()
        resources.callback(classifier.model.close)
        for name, cohort in config["cohorts"].items():
            cache = cached_scores(cohort)
            group = []
            for case in rows(cohort["panel"]):
                if monotonic() >= stop:
                    raise TimeoutError("The fixed original and companion view pairs did not finish")
                if case["evidence"] == case["challenger_evidence"]:
                    raise ValueError(f"Duplicated original view: {case['id']}")
                before, reused = measure_reference(classifier, case, cache)
                enriched = {**case, "evidence": case["challenger_evidence"]}
                companion = classifier.measure({**enriched, "menu": current_menu(classifier, enriched)})
                prediction = companion["prediction"]
                support = bool(prediction and corroborates_caption(enriched, prediction, classifier.catalog, captions))
                chosen = compare(before, companion, support, config["source_score_limit"])
                item = {"id": case["id"], "original": before, "companion": companion,
                        "corroborated_companion": chosen, "caption_corroborated": support}
                counts.update({"baseline reuses": reused, "baseline forwards": not reused and before["reference_key"] is not None,
                               "companion forwards": companion["reference_key"] is not None, "corroborated": support})
                measured.append(item)
                group.append(item)
                by_format[case["format"]].append(item)
            results[name] = paired_results(group)
            update_current(phase=f"Compared {len(measured)} verified original and companion views", device=device,
                           hill_metrics={"paired cases": len(measured), **counts})
    output = FOLDER / f"{config['id']}.json"
    seconds = monotonic() - started
    report = {"catalog": classifier.catalog.version, "backend": device, "case_pairs": len(measured),
              "seconds": seconds, "pairs_per_minute": len(measured) * 60 / seconds,
              "counts": counts, "overall": paired_results(measured), "cohorts": results,
              "by_format": {name: paired_results(group) for name, group in by_format.items()},
              "accepted": persist(output.with_suffix(".jsonl.gz"), measured)}
    write_json(output, report)
    update_current(phase=f"Measured paired source evidence on {len(measured)} verified articles",
                   device=device, scores={"Native companion article views": report["overall"]["scores"]},
                   hill_metrics={"paired cases": len(measured), "pairs per minute": report["pairs_per_minute"], **counts},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)})


if __name__ == "__main__":
    main()
