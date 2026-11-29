"""Replay full preview JSON with the proposed sold-subject review policy."""

import argparse
from collections import Counter
from pathlib import Path
from time import monotonic

from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_confidence_fit import rows
from hill_confidence_output_parity import RecordedChoices
from hill_model import assert_inputs, bounded_stop
from tasks.ezbaseclassification.deliverables.Cliscript.classify import ReferenceClassifier, load_reference, terms
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.confidence_pasted_supplier import confidence_evidence
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.sold_subject import SoldSubjectEvidence
from teacher import FOLDER, PROGRESS, update_current

from runtime.ingest import Product


REVIEW_REASON = "contradictory_product_context"


def classify_with_role_candidate(classifier, subject, article, before):
    outcome = before["Classification"][0]
    if outcome["Status"] != "classified":
        return before
    detail = outcome["EzBaseClassification"]
    leaf = "/".join(detail[f"Classification{level}Id"] for level in range(1, 5))
    recovered = confidence_evidence(article.evidence, terms)
    if subject.contradicts(article.evidence, recovered, leaf):
        return classifier.finish(article, "needs_review", REVIEW_REASON)
    return before


def verify_pair(before, after, archived, expected_change, same_calibration):
    original, candidate = (result["Classification"][0] for result in (before, after))
    detail = original["EzBaseClassification"]
    leaf = "/".join(detail[f"Classification{level}Id"] for level in range(1, 5)) if detail else None
    if (original["Status"], original["Reason"], leaf) != (
            archived["status"], archived["reason"], archived["prediction"]):
        raise ValueError("The baseline no longer reproduces the archived preview output")
    probability = original["Confidence"]
    if (same_calibration and probability != archived["confidence"]
            or (original["Status"] == "classified") != (probability is not None)):
        raise ValueError("The baseline preview returned an invalid confidence for the matched decision")
    if expected_change:
        delta = {"Status": "needs_review", "Confidence": None,
                 "EzBaseClassification": None, "Reason": {"Code": REVIEW_REASON}}
        required = {**before, "Classification": [{**original, **delta}]}
        if original["Status"] != "classified" or after != required:
            raise ValueError("A verified review changed JSON outside the issued decision")
    elif after != before:
        raise ValueError("The policy modified an outcome beyond its verified review condition")
    return candidate["Status"]


def measure(config, classifier, subject, candidate, stop):
    recorder = RecordedChoices(classifier.base_reference, classifier.recipe)
    classifier.model = recorder
    if candidate is not None:
        candidate.model = recorder
    changed = {row["id"] for path, key in config["change_receipts"].items() for row in read_json(ROOT / path)[key]}
    results, seen, changes = {}, set(), []
    for name, path in config["cohorts"].items():
        receipt = read_json(ROOT / path)
        archive = {row["id"]: row for row in rows(receipt["accepted"])}
        same_calibration = receipt.get("confidence_profile") in config["matching_calibrations"]
        counts = Counter()
        expected_ids = set()
        for row in rows(receipt["panel"]):
            if monotonic() >= stop:
                raise TimeoutError("The bounded subject JSON comparison did not complete")
            identity = row["id"]
            if identity in seen:
                raise ValueError("A registered JSON comparison row was reused")
            seen.add(identity)
            expected_ids.add(identity)
            outcome = archive[identity]
            recorder.recorded = outcome
            article = Product(row.get("source", "<frozen article>"), row.get("location", identity),
                              row.get("product_id", identity), row.get("supplier_id"), row["evidence"],
                              row["language"], row.get("reason"))
            before = classifier.classify(article)
            if candidate is not None:
                after = candidate.classify(article)
            else:
                after = classify_with_role_candidate(classifier, subject, article, before)
            status = verify_pair(before, after, outcome, identity in changed, same_calibration)
            counts.update({"products": 1, "known_exact": bool(row["expected"] and row["expected"] == outcome["prediction"]),
                           "new_role_reviews": identity in changed, "final_issued": status == "classified"})
            if identity in changed:
                changes.append({"id": identity, "before": before, "after": after})
        if expected_ids != archive.keys():
            raise ValueError("The frozen source panel and captured outputs have different article identities")
        results[name] = dict(counts)
    if any(identity not in seen for identity in changed):
        raise ValueError("A verified change was not covered by the JSON replay")
    return results, changes, recorder.cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    started = monotonic()
    stop = bounded_stop(started, config, read_json(PROGRESS), reserve=25)
    meta, recipe, catalog, adapter, typed, profile = load_reference("cpu")
    if profile is None or profile.identifier != config["profile_id"] or catalog.version != config["catalog"]:
        raise ValueError("The loaded preview does not match the frozen role JSON comparison")
    classifier = ReferenceClassifier(meta, {**recipe, "sold_subject_review": False}, catalog, adapter, typed, profile, "cpu")
    candidate = None
    if config.get("test_runtime_policy"):
        candidate = ReferenceClassifier(meta, {**recipe, "sold_subject_review": True}, catalog, adapter, typed, profile, "cpu")
    subject = SoldSubjectEvidence(catalog, terms)
    results, changes, forwards = measure(config, classifier, subject, candidate, stop)
    output = FOLDER / f"{config['id']}.json"
    write_json(output, {
        "catalog": catalog.version, "profile": profile.identifier, "results": results,
        "pairs": sum(view["products"] for view in results.values()), "changes": changes,
        "runtime_policy": candidate is not None, "archived_score_calls": forwards,
        "new_model_forwards": 0, "seconds": monotonic() - started,
    })
    update_current(phase="Compared complete JSON on matched reference and role-review policies",
                   hill_metrics={"JSON pairs": sum(view["products"] for view in results.values()),
                                 "new role reviews": len(changes)}, device="cpu",
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)})


if __name__ == "__main__":
    main()
