"""Measure a deterministic catalog resolver over checksum-matched prior decisions."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from importlib import import_module
import json
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from statistics import fmean
import sys
from time import monotonic

from archive_trial import reader
from article_field_retrieval import ARTICLE_FIELD_MODES
from article_standard_review import ArticleStandardReview
from breadth_trial import RESOLVER_TYPES, load_panel, recorded_predictions
from framework.experiments.runner import now
from framework.methodology.state import ROOT, digest, identifier, read_json, write_json
from framework.release_management.releases import verify
from long_trial import TASK, page
from title_trial import predicted, quality
from unresolved_variant_review import UnresolvedVariantReview


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    spec = read_json(args.spec)
    folder = args.spec.parent
    number = spec["round"]
    progress = read_json(folder / "progress.json")
    report = TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html"
    wall = datetime.fromisoformat(spec["wall_deadline"]) - timedelta(seconds=15)
    current = {"round": number, "hypothesis": spec["hypothesis"], "status": "running", "started_at": now(),
               "metrics": {}, "device": "cpu", "panels": {}, "panel_scores": {}, "resolver_replay": {},
               "comparison_mode": "recorded_semantic_fallback_with_deterministic_resolver"}

    def available():
        return monotonic() < args.deadline - 15 and datetime.now(timezone.utc) < wall

    def publish(phase):
        rss = getrusage(RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
        current.update(phase=phase, updated_at=now(), peak_process_rss_bytes=rss)
        write_json(folder / f"result-{number:02}.json", current)
        page(report, progress, current)

    publish("Verifying the sealed runtime and contrasts with recorded outcomes")
    bundle = ROOT / ".artifacts/releases/product-classification" / identifier(spec["bundle"])
    manifest = verify(bundle)
    bundle_hash = digest(bundle / "manifest.json")
    expected_bundle = spec.get("reference", {}).get("manifest_sha256")
    if expected_bundle and bundle_hash != expected_bundle:
        raise ValueError("The deterministic replay package changed")
    package = "deterministic_replay_runtime"
    file_reader = reader(bundle, package)
    classifier = import_module(f"{package}.classifier").Classifier(bundle)
    resolver_name = spec["resolver"]
    if resolver_name == "standard_conflict_evidence":
        raise ValueError("Use a catalog resolver or the explicit review guard")
    resolver_types = {**RESOLVER_TYPES, "unresolved_variant_review": lambda _: UnresolvedVariantReview(),
                      "article_standard_review": lambda _: ArticleStandardReview()}
    resolver = resolver_types[resolver_name](classifier.catalog)
    review_resolver = resolver_name in {"explicit_review", "unresolved_variant_review", "article_standard_review"}
    current["standalone_bundle"] = {"release_id": manifest["release_id"], "path": bundle.relative_to(ROOT).as_posix(),
                                    "manifest_sha256": bundle_hash}
    complete = True
    with (folder / f"diagnostics-{number:02}.jsonl").open("x", encoding="utf-8") as output:
        for suite, panel in spec["panels"].items():
            source = spec["recorded_sources"][suite]
            old_run = next(item for item in progress["rounds"] if item["round"] == source["round"])
            config = read_json(TASK / "experiments/configs" / f"{spec['session']}-{source['round']:02}.json")
            source_arm = source.get("arm", "reference")
            policy = config["arm_policies"][source_arm]
            supported_controls = {"retrieval_mode", "trace_scores"}
            if resolver_name == "unresolved_variant_review":
                supported_controls |= {"article_context_options", "unresolved_supply_review"}
            if (policy.get("retrieval_mode") not in {"baseline", *ARTICLE_FIELD_MODES}
                    or policy.keys() - supported_controls):
                raise ValueError("Expected a previously reviewed unadapted baseline")
            method = {**spec, "recorded_reference": {"round": source["round"], "arm": source_arm},
                      "sample_seed": config["sample_seed"], "adapter": config.get("adapter"),
                      "panels": {suite: panel}, "arm_policies": {"reference": policy}}
            saved = recorded_predictions(method, bundle_hash, old_run["device"])
            if len(saved.get(suite, {})) != panel["count"]:
                raise ValueError("Every article must have the recorded baseline before replay")
            rows, products = load_panel(panel, config["sample_seed"], file_reader, classifier, manifest, folder)
            current["panels"][suite] = {"target": len(rows), "paired": 0,
                "dataset_sha256": panel["native_review"]["sha256"] if panel.get("native_review") else panel["sha256"],
                "groups": len({row["group"] for row in rows}),
                "families": len({row["expected"].rsplit("/", 1)[0] for row in rows if row["expected"]}),
                "label": panel["label"], "evidence_kind": "native provisional" if panel.get("native_review") else panel["split"],
                "unresolved": sum(row.get("validation_status") == "unresolved" for row in rows)}
            scores, groups = defaultdict(list), defaultdict(lambda: defaultdict(list))
            counts = Counter()
            for row in rows:
                if not available():
                    complete = False
                    break
                item = products[row["id"]]
                baseline = saved[suite][row["id"]]
                if (row["expected"], row["group"]) != (baseline["expected"], baseline["group"]):
                    raise ValueError("Recorded reference differs from the expected article")
                decision = resolver.choose(item) if not item.reason else None
                if decision:
                    if review_resolver:
                        structured = classifier.finish(item, "needs_review", decision)
                    else:
                        language = classifier.catalog.language("nl-NL", decision)
                        if not language:
                            raise ValueError("Resolver chose a leaf without a valid description language")
                        structured = classifier.finish(item, "classified", None, classifier.catalog.result(decision, language), "nl-NL")
                    status, label = predicted(structured)
                    challenger = {**baseline, "status": status, "prediction": label,
                                  "candidates": [label] if label else [], "method": "challenger", "recorded_reference": False,
                                  "resolver": resolver_name, "latency_seconds": None, "model_seconds": None}
                    counts["resolved"] += 1
                else:
                    challenger = {**baseline, "method": "challenger", "recorded_reference": True,
                                  "resolver": None, "latency_seconds": None, "model_seconds": None}
                    counts["recorded_fallback"] += 1
                reference = {**baseline, "method": "reference", "recorded_reference": True,
                             "latency_seconds": None, "model_seconds": None}
                for outcome in (reference, challenger):
                    arm, expected, prediction = outcome["method"], row["expected"], outcome["prediction"]
                    if row.get("validation_status") != "unresolved":
                        scores[arm].append((expected, prediction == expected, outcome["status"], prediction, outcome["candidates"]))
                        if expected:
                            groups[arm][row["group"]].append(prediction == expected)
                    output.write(json.dumps(outcome, ensure_ascii=False) + "\n")
                current["panels"][suite]["paired"] += 1
            current["panel_scores"][suite] = {arm: {**quality(scores[arm]), "group_weighted_exact":
                fmean(fmean(values) for values in groups[arm].values()) if groups[arm] else None}
                for arm in ("reference", "challenger")}
            current["resolver_replay"][suite] = {**counts, "recorded_round": source["round"]}
            output.flush()
            publish(f"Replayed {current['panels'][suite]['paired']} matched cases in {suite}")
    current.update(status="measured" if complete else "partial", finished_at=now())
    publish("Saved deterministic resolver comparisons using recorded semantic outcomes")


if __name__ == "__main__":
    main()
