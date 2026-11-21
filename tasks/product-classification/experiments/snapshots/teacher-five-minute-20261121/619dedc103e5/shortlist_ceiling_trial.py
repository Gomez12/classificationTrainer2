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
    result["scope"] = {"panel": suite, "groups": len({row["group"] for row, _ in observations}),
                       "families": len({row["expected"].rsplit("/", 1)[0] for row, _ in observations}),
                       "input_records": len(rows), "dataset_sha256": panel["native_review"]["sha256"]}
    diagnostic = folder / f"diagnostics-{spec['round']:02}.jsonl"
    publish("Injecting the provisional exact candidate at two positions with the same lexical score")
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
            if counts["paired"] % 2:
                variants = dict(reversed(list(variants.items())))
            probes = {slot: score_probe(classifier, search, product, options) for slot, options in variants.items()}
            if any(probe["status"] in {"invalid_input", "error"} for probe in probes.values()):
                raise ValueError("A diagnostic model call returned a technical failure")
            successes = {slot: probe["prediction"] == expected for slot, probe in probes.items()}
            for slot, probe in probes.items():
                counts[f"{slot}_correct"] += successes[slot]
                counts[f"{slot}_needs_review"] += probe["status"] == "needs_review"
                counts[f"{slot}_wrong"] += probe["status"] == "classified" and not successes[slot]
            counts["both_correct"] += all(successes.values())
            counts["any_correct"] += any(successes.values())
            counts["position_changed_outcome"] += (
                (probes["early"]["status"], probes["early"]["prediction"]) !=
                (probes["late"]["status"], probes["late"]["prediction"])
            )
            counts["paired"] += 1
            output.write(json.dumps({"id": row["id"], "group": row["group"], "expected": expected,
                                     "original_prediction": original["prediction"], "original_status": original["status"],
                                     "probes": probes}) + "\n")
            output.flush()
            if counts["paired"] % 4 == 0:
                publish(f"Matched provisional-label diagnostic · {counts['paired']}/{len(observations)}")
    result["status"] = "measured" if counts["paired"] == len(observations) else "partial"
    publish("Saved the diagnostic outcomes separately from deployment-quality metrics")


if __name__ == "__main__":
    main()
