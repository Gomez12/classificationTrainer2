"""Compare a guarded second shortlist against the locked F16 preview."""

import argparse
from collections import Counter
from contextlib import ExitStack
from math import isfinite
from pathlib import Path
from time import monotonic

from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_archive_supplied_item_trial import cached_scores
from hill_confidence_fit import rows
from hill_evaluate import paired_measures
from hill_model import assert_inputs, bounded_stop, conversation, top_result
from hill_multiview_menus import diverse_completion
from hill_native_shortlist_depth import search_views
from hill_reviewed_supplier_measure import load_classifier, measure_reference
from hill_teacher_archive_error_analysis import raw_choice
from hill_teacher_archive_replay import metrics
from tasks.ezbaseclassification.deliverables.Cliscript.classify import confidence_evidence
from teacher import FOLDER, PROGRESS, update_current

from runtime.catalog import terms
from runtime.ingest import Product
from runtime.retrieval import evidence_terms
from runtime.role_retrieval import product_fields


def retry_menu(views, original, incumbent):
    support = {}
    omit = set(original)
    for choices in views.values():
        for rank, path in enumerate(choices, start=1):
            if path not in omit:
                support.setdefault(path, []).append(1 / (4 + rank))
    ranked = sorted(support, key=lambda path: (-max(support[path]) - 0.40 * sum(support[path]), path))
    return diverse_completion([incumbent], ranked, width=8)


def score_prompt(classifier, case, original, menu, margin):
    localized = {**case, "language": original["choice_locale"]}
    messages = conversation(localized, menu, classifier.instructions, Product, classifier.catalog,
                            unknown_choice_locales=classifier.recipe["catalog_option_aliases_for_unknown_language"])
    scores, seconds = classifier.model.choose(messages, len(menu))
    if not all(isfinite(value) for value in scores.values()) or len(scores) != len(menu) + 1:
        raise ValueError(f"Invalid shortlist score vector: {case['id']}")
    result = top_result(case, menu, scores, margin, seconds)
    leaf = result["prediction"]
    if leaf and classifier.sold_subject:
        evidence = case["evidence"]
        if classifier.sold_subject.contradicts(evidence, confidence_evidence(evidence, terms), leaf):
            result["prediction"] = None
    return result


def retry(classifier, case, original, views, policy):
    incumbent = original["prediction"] or raw_choice(original) or original["menu"][0]
    menu = retry_menu(views, original["menu"], incumbent)
    if len(menu) == 1:
        return original, original, None, None
    second = score_prompt(classifier, case, original, menu, policy["minimum_retry_margin"])
    candidate = second["prediction"]
    if not candidate or candidate in original["menu"]:
        return original, original, second, None
    verification = score_prompt(classifier, case, original, [incumbent, candidate], policy["minimum_final_margin"])
    return second, second if verification["prediction"] == candidate else original, second, verification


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
    frozen_views = {row["id"]: row for row in rows(config["frozen_views"])} if "frozen_views" in config else {}
    if frozen_views and frozen_views.keys() != {row["id"] for row in cases}:
        raise ValueError("Frozen search views do not cover the article panel")
    classifier, device = load_classifier(config, progress)
    counts = Counter()
    measured = []
    with ExitStack() as resources:
        classifier.warm()
        resources.callback(classifier.model.close)
        for case in cases:
            if monotonic() >= stop:
                break
            original, reused = measure_reference(classifier, case, cache)
            candidate, final, expanded, verification = original, original, None, None
            activated = bool(original["menu"]) and (
                not original["prediction"] or original["confidence"] <= config["policy"]["maximum_confidence"])
            if activated:
                if saved := frozen_views.get(case["id"]):
                    if saved["expected"] != case["expected"] or saved["menu"] != original["menu"]:
                        raise ValueError(f"Frozen search views differ from the reference: {case['id']}")
                    views = saved["candidate_views"]
                else:
                    views = search_views(case, classifier.weighted, classifier.lexical, classifier.roles,
                                         terms, evidence_terms, product_fields)
                candidate, final, expanded, verification = retry(classifier, case, original, views, config["policy"])
            counts.update({
                "reused baselines": int(reused),
                "new baseline forwards": int(not reused and original["reference_key"] is not None),
                "eligible for retry": int(activated),
                "retry forwards": int(expanded is not None),
                "verification forwards": int(verification is not None),
                "new exact option in retry": int(expanded is not None and case["expected"] in expanded["menu"]
                                                and case["expected"] not in original["menu"]),
                "changed decisions after verification": int(final["prediction"] != original["prediction"]),
            })
            measured.append({"id": case["id"], "baseline": original, "retry_only": candidate, "verified_retry": final,
                             "expanded": expanded, "verification": verification})
            if len(measured) % 40 == 0:
                update_current(phase=f"Compared the second shortlist on {len(measured)} of {len(cases)} supplier cases",
                               device=device, hill_metrics={"paired cases": len(measured), **counts})
    if not measured:
        raise TimeoutError("No second-shortlist comparisons finished")
    arms = ("baseline", "retry_only", "verified_retry")
    scores = {arm: metrics([row[arm] for row in measured]) for arm in arms}
    pairs = {arm: paired_measures((row["baseline"], row[arm]) for row in measured) for arm in arms[1:]}
    output = FOLDER / f"{config['id']}.json"
    seconds = monotonic() - begun
    report = {"catalog": classifier.catalog.version, "backend": device, "panel": config["panel"], "policy": config["policy"],
              "paired": len(measured), "target": len(cases), "counts": counts, "seconds": seconds,
              "pairs_per_minute": 60 * len(measured) / seconds, "scores": scores, "paired_metrics": pairs,
              "accepted": persist(output.with_suffix(".jsonl.gz"), measured)}
    write_json(output, report)
    update_current(phase=f"Measured the second shortlist on {len(measured)} reviewed supplier cases", device=device,
                   scores={"Second shortlist on reviewed suppliers": scores},
                   hill_metrics={"paired cases": len(measured), "pairs per minute": report["pairs_per_minute"], **counts},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)})


if __name__ == "__main__":
    main()
