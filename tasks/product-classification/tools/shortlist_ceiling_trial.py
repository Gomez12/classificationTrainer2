"""Measure the original scorer after supplying a known provisional label.

This diagnostic sees evaluation answers. Its predictions are ineligible for
release, training, and normal classification performance comparisons.
"""

import argparse
from collections import Counter
from datetime import datetime, timedelta, timezone
from importlib import import_module
import json
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
import sys
from time import monotonic

from archive_trial import reader
from breadth_trial import load_panel, recorded_predictions
from framework.experiments.runner import now
from framework.methodology.state import ROOT, digest, identifier, read_json, write_json
from framework.release_management.releases import verify
from long_trial import TASK, page
from score_diagnostics_trial import ChoiceRecorder, POLICIES, replay
from title_trial import predicted


class FixedCandidates:
    def __init__(self, original, ranked):
        self.baseline = original.baseline
        self.query = original.query
        self.ranked = ranked

    def retrieve_product(self, product, limit):
        return self.ranked[:limit]


def score_probe(classifier, search, product, ranked):
    classifier.series_search = FixedCandidates(search, ranked)
    try:
        result, info = classifier.classify(product)
    finally:
        classifier.series_search = search
    if info["model_seconds"] is None or info["candidates"] != [leaf for leaf, _ in ranked]:
        raise ValueError("The diagnostic did not reach the original scorer with the specified options")
    status, leaf = predicted(result)
    return {"status": status, "prediction": leaf, "margin": info["margin"],
            "semantic_seconds": info["model_seconds"], "candidates": info["candidates"]}


def previous_probes(spec, archive, folder):
    if not (recorded := spec.get("trace_previous_probe")):
        return {}
    run = next(item for item in archive["rounds"] if item["round"] == recorded["round"])
    path = folder / f"diagnostics-{recorded['round']:02}.jsonl"
    if (run["status"] != "measured" or not run.get("teacher_review")
            or digest(path) != run["diagnostics"]["sha256"] or digest(path) != recorded["sha256"]):
        raise ValueError("The preceding outcome-aware diagnostic differs from the configured fingerprint")
    with path.open(encoding="utf-8") as stream:
        return {row["id"]: row for row in map(json.loads, stream)}


def capture_scores(classifier, ranked, expected, prior, measured, semantic, counts):
    keys = ("status", "prediction", "candidates")
    if any(measured[key] != prior["probes"]["early"][key] for key in keys):
        raise ValueError("Scoring instrumentation changed the previous decision or candidate list")
    raw = classifier.model.scores
    expected_choice = semantic.CHOICES[1]
    materialized = {}
    for policy in POLICIES:
        chosen, first, margin = replay(raw, ranked, classifier.config, semantic.CHOICES, semantic.ABSTAIN, policy)
        materialized[policy] = {"prediction": chosen, "choice": first, "margin": margin}
        counts[f"{policy}_expected_leads"] += first == expected_choice
        counts[f"{policy}_exact_issued"] += chosen == expected
    counts["reproduced_previous_early"] += 1
    counts["raw_expected_leads_candidates"] += expected_choice == max(
        semantic.CHOICES[:len(ranked)], key=raw.get)
    return {"raw_scores": raw, "lexical_scores": [score for _, score in ranked],
            "choices": materialized}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    spec = read_json(args.spec)
    folder = args.spec.parent
    archive = read_json(folder / "progress.json")
    report = TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html"
    wall = datetime.fromisoformat(spec["wall_deadline"])
    counts = Counter()
    result = {"round": spec["round"], "hypothesis": spec["hypothesis"], "status": "running",
              "started_at": now(), "metrics": {}, "shortlist_diagnostic": counts,
              "evidence": "Outcome-aware intervention on provisional held-out labels",
              "release_eligible": False, "training_eligible": False}

    def publish(phase):
        result.update(phase=phase, updated_at=now(),
                      peak_process_rss_bytes=getrusage(RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024))
        write_json(folder / f"result-{spec['round']:02}.json", result)
        page(report, archive, result)

    publish("Loading the original sealed scorer and matched prior outcomes")
    bundle = ROOT / ".artifacts/releases/product-classification" / identifier(spec["bundle"])
    manifest = verify(bundle)
    fingerprint = digest(bundle / "manifest.json")
    if fingerprint != spec["reference"]["manifest_sha256"] or len(spec["panels"]) != 1:
        raise ValueError("The diagnostic requires one pinned reference and native panel")
    if any(arm != {"retrieval_mode": "baseline"} for arm in spec["arm_policies"].values()):
        raise ValueError("The diagnostic must use unchanged runtime options")
    package = "shortlist_ceiling_runtime"
    parse_file = reader(bundle, package)
    classifier = import_module(f"{package}.classifier").Classifier(bundle, args.model_dir)
    classifier.warm()
    result["device"] = classifier.model.device
    semantic = import_module(f"{package}.semantic")
    previous = previous_probes(spec, archive, folder)
    search = import_module(f"{package}.legacy_article_search").LegacyArticleSearch(
        classifier.search, "legacy_article_confirmed"
    )
    suite, panel = next(iter(spec["panels"].items()))
    rows, products = load_panel(panel, spec["sample_seed"], parse_file, classifier, manifest, folder)
    recorded = recorded_predictions(spec, fingerprint, classifier.model.device)[suite]
    observations = []
    for row in rows:
        original = recorded[row["id"]]
        expected = row["expected"]
        if (original["expected"], original["group"], original["validation_status"]) != (
                expected, row["group"], row["validation_status"]):
            raise ValueError("The provisional label or sample group changed")
        if not expected or row["validation_status"] == "unresolved":
            continue
        counts["eligible"] += 1
        if expected in original["candidates"]:
            counts["original_offered"] += 1
            counts["original_correct"] += original["prediction"] == expected
        elif original["model_seconds"] is not None:
            observations.append((row, original))
        else:
            counts["missing_before_semantic_scoring"] += 1
    counts["missing_with_original_semantic_call"] = len(observations)
    if previous:
        if set(previous) != {row["id"] for row, _ in observations}:
            raise ValueError("The preceding diagnostic sampled a different set of products")
        classifier.model = ChoiceRecorder(classifier.model)
    result["scope"] = {"panel": suite, "groups": len({row["group"] for row, _ in observations}),
                       "families": len({row["expected"].rsplit("/", 1)[0] for row, _ in observations}),
                       "input_records": len(rows), "dataset_sha256": panel["native_review"]["sha256"]}
    diagnostic = folder / f"diagnostics-{spec['round']:02}.jsonl"
    publish("Tracing raw option scores at the previously measured position" if previous else
            "Injecting the provisional exact candidate at two positions with the same lexical score")
    with diagnostic.open("x", encoding="utf-8") as output:
        for row, original in observations:
            if monotonic() >= args.deadline - 15 or datetime.now(timezone.utc) >= wall - timedelta(seconds=15):
                break
            product = products[row["id"]]
            ranked = search.retrieve_product(product, classifier.config["hybrid_limit"])
            if [leaf for leaf, _ in ranked] != original["candidates"] or len(ranked) < 3:
                raise ValueError("Fresh retrieval differs from the saved shortlist")
            expected = row["expected"]
            replacement = (expected, ranked[-1][1])
            variants = {"early": [ranked[0], replacement, *ranked[1:-1]],
                        "late": [*ranked[:-1], replacement]}
            if previous:
                variants = {"early": variants["early"]}
            elif counts["paired"] % 2:
                variants = dict(reversed(list(variants.items())))
            probes = {slot: score_probe(classifier, search, product, options) for slot, options in variants.items()}
            if any(probe["status"] in {"invalid_input", "error"} for probe in probes.values()):
                raise ValueError("A diagnostic model call returned a technical failure")
            successes = {slot: probe["prediction"] == expected for slot, probe in probes.items()}
            for slot, probe in probes.items():
                counts[f"{slot}_correct"] += successes[slot]
                counts[f"{slot}_needs_review"] += probe["status"] == "needs_review"
                counts[f"{slot}_wrong"] += probe["status"] == "classified" and not successes[slot]
            score_evidence = {}
            if previous:
                score_evidence = capture_scores(
                    classifier, variants["early"], expected, previous[row["id"]], probes["early"], semantic, counts)
            else:
                counts["both_correct"] += all(successes.values())
                counts["any_correct"] += any(successes.values())
                counts["position_changed_outcome"] += (
                    (probes["early"]["status"], probes["early"]["prediction"]) !=
                    (probes["late"]["status"], probes["late"]["prediction"])
                )
            counts["paired"] += 1
            output.write(json.dumps({"id": row["id"], "group": row["group"], "expected": expected,
                                     "original_prediction": original["prediction"], "original_status": original["status"],
                                     "probes": probes, **score_evidence}) + "\n")
            output.flush()
            if counts["paired"] % 4 == 0:
                publish(f"Matched provisional-label diagnostic · {counts['paired']}/{len(observations)}")
    result["status"] = "measured" if counts["paired"] == len(observations) else "partial"
    publish("Saved the diagnostic outcomes separately from deployment-quality metrics")


if __name__ == "__main__":
    main()
