"""Fit and independently check a review guard for weakly supported supplier paths."""

import argparse
from contextlib import ExitStack
from itertools import product
from pathlib import Path
from time import monotonic

from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from golden_input_scope import COMPATIBILITY
from hill_archive_supplied_item_trial import cached_scores
from hill_confidence_fit import rows
from hill_confidence_measure import load_reference
from hill_evaluate import paired_measures
from hill_model import assert_inputs, bounded_stop
from hill_native_shortlist_depth import search_views
from hill_reviewed_supplier_measure import load_classifier, measure_reference
from hill_teacher_archive_replay import metrics
from teacher import FOLDER, PROGRESS, update_current

from runtime.catalog import terms
from runtime.retrieval import evidence_terms
from runtime.role_retrieval import product_fields


def support(catalog, evidence, leaf, views):
    name, details, traits = product_fields(evidence)
    supplied = set(terms(" ".join(COMPATIBILITY.split(value, maxsplit=1)[0] for value in (name, details, traits))))
    captions = [set(terms(label)) for label in catalog.nodes[leaf].values() if label]
    coverage = max((len(caption & supplied) / len(caption) for caption in captions if caption), default=0.0)
    votes = sum(leaf in views[key][:5] for key in ("title", "description", "roles", "full_text"))
    return {"caption_coverage": coverage, "views_in_top_five": votes}


def guard(item, policy):
    original, evidence = item["baseline"], item["support"]
    if (evidence is not None and original["confidence"] <= policy["maximum_confidence"]
            and evidence["caption_coverage"] < policy["minimum_caption_coverage"]
            and evidence["views_in_top_five"] < policy["minimum_votes"]):
        return {**original, "prediction": None}
    return original


def development(config):
    _, recipe, catalog, _, locale, profile = load_reference("cpu")
    if (catalog.version != config["catalog"] or recipe["checkpoint"] != config["adapter"]
            or recipe["rank_margins"] != config["rank_margins"] or locale != config["typed_choice_locale"]
            or profile is None or profile.identifier != config["confidence_profile"]):
        raise ValueError("The archived evidence belongs to a different classifier")
    cases = rows(config["frozen_views"])
    cache = cached_scores(config)
    if cache.keys() != {case["id"] for case in cases}:
        raise ValueError("Candidate evidence and decision archives have different identities")
    for case in cases:
        row = cache[case["id"]]
        if any(case[key] != row[key] for key in ("expected", "group", "menu", "language", "format")):
            raise ValueError(f"Evidence and baseline do not match: {case['id']}")
        details = support(catalog, case["evidence"], row["prediction"], case["candidate_views"]) if row["prediction"] else None
        yield {"id": case["id"], "baseline": row, "support": details, "reused": True}


def holdout(config, progress, stop):
    classifier, device = load_classifier(config, progress)
    cache = cached_scores(config)
    cases = rows(config["panel"])
    with ExitStack() as resources:
        classifier.warm()
        resources.callback(classifier.model.close)
        for number, case in enumerate(cases, start=1):
            if monotonic() >= stop:
                raise TimeoutError("The independent supplier review panel did not finish")
            row, reused = measure_reference(classifier, case, cache)
            details = None
            if row["prediction"] and row["confidence"] <= config["policy"]["maximum_confidence"]:
                views = search_views(case, classifier.weighted, classifier.lexical, classifier.roles,
                                     terms, evidence_terms, product_fields)
                details = support(classifier.catalog, case["evidence"], row["prediction"], views)
            yield {"id": case["id"], "baseline": row, "support": details, "reused": reused}
            if number % 30 == 0:
                update_current(phase=f"Scored {number} of {len(cases)} independent supplier groups", device=device,
                               hill_metrics={"paired cases": number})


def compare(measured, policy):
    return paired_measures((item["baseline"], guard(item, policy)) for item in measured)


def select(measured, grid):
    fields = ("maximum_confidence", "minimum_caption_coverage", "minimum_votes")
    candidates = []
    for choice in product(*(grid[key] for key in fields)):
        policy = dict(zip(fields, choice, strict=True))
        impact = compare(measured, policy)
        if impact["eligible"]["correct_regressions"] == 0:
            controls = impact["review_controls"]["new_correct_reviews"]
            wrong = impact["eligible"]["fewer_wrong_issues"]
            candidates.append(((-controls, -wrong, *choice), policy))
    if not candidates:
        raise ValueError("No review guard preserved the development exact decisions")
    return min(candidates)[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    begun = monotonic()
    progress = read_json(PROGRESS)
    stop = bounded_stop(begun, config, progress, reserve=30)
    if "policy" in config:
        measured = list(holdout(config, progress, stop))
        policy = config["policy"]
        device = "f16-metal"
    else:
        measured = list(development(config))
        policy = select(measured, config["parameter_grid"])
        device = "cpu"
    if not measured:
        raise ValueError("The supplier review panel is empty")
    output = FOLDER / f"{config['id']}.json"
    scores = {"baseline": metrics([item["baseline"] for item in measured]),
              "evidence_review": metrics([guard(item, policy) for item in measured])}
    for item in measured:
        item["evidence_review"] = guard(item, policy)
    seconds = monotonic() - begun
    report = {"catalog": config["catalog"], "backend": device, "policy": policy, "paired": len(measured),
              "scores": scores, "paired_metrics": compare(measured, policy), "seconds": seconds,
              "reused_decisions": sum(item["reused"] for item in measured),
              "model_forwards": sum(not item["reused"] and item["baseline"]["reference_key"] is not None for item in measured),
              "pairs_per_minute": len(measured) * 60 / seconds,
              "accepted": persist(output.with_suffix(".jsonl.gz"), measured)}
    write_json(output, report)
    update_current(phase=f"Compared evidence-dependent review on {len(measured)} original supplier articles", device=device,
                   scores={"Evidence-dependent supplier review": scores},
                   hill_metrics={"paired cases": len(measured), "pairs per minute": report["pairs_per_minute"]},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)})


if __name__ == "__main__":
    main()
