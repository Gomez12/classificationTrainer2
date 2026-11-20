"""Check which recorded adapter decisions have corroborating structured evidence."""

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
from breadth_trial import load_panel, recorded_predictions
from framework.experiments.runner import now
from framework.methodology.state import ROOT, digest, identifier, read_json, write_json
from framework.release_management.releases import verify
from long_trial import TASK, page
from title_trial import predicted, quality
from typed_standard_gate import TypedStandardGate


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
               "comparison_mode": "recorded_adapter_paired_with_structured_standard_gate"}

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
    package = "deterministic_replay_runtime"
    file_reader = reader(bundle, package)
    classifier = import_module(f"{package}.classifier").Classifier(bundle)
    gate = TypedStandardGate(classifier.catalog)
    current["standalone_bundle"] = {"release_id": manifest["release_id"], "path": bundle.relative_to(ROOT).as_posix(),
                                    "manifest_sha256": bundle_hash}
    complete = True
    with (folder / f"diagnostics-{number:02}.jsonl").open("x", encoding="utf-8") as output:
        for suite, panel in spec["panels"].items():
            source = spec["recorded_sources"][suite]
            old_run = next(item for item in progress["rounds"] if item["round"] == source["round"])
            config = read_json(TASK / "experiments/configs" / f"{spec['session']}-{source['round']:02}.json")
            policies = {"reference": {"retrieval_mode": "baseline"},
                        "challenger": {"retrieval_mode": "baseline", "adapted": True}}
            if config["arm_policies"] != policies or not config.get("adapter"):
                raise ValueError("The replay requires a diagnostic pair with an unadapted and adapted scorer")
            recorded = {}
            for arm, policy in policies.items():
                method = {**spec, "recorded_reference": {"round": source["round"], "arm": arm},
                          "sample_seed": config["sample_seed"], "adapter": config["adapter"],
                          "panels": {suite: panel}, "arm_policies": {"reference": policy}}
                saved = recorded_predictions(method, bundle_hash, old_run["device"])
                if len(saved.get(suite, {})) != panel["count"]:
                    raise ValueError("Every article must have both recorded decisions before replay")
                recorded[arm] = saved[suite]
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
                baseline = recorded["reference"][row["id"]]
                alternate = recorded["challenger"][row["id"]]
                expected = (row["expected"], row["group"])
                if any(expected != (record["expected"], record["group"]) for record in (baseline, alternate)):
                    raise ValueError("A recorded prediction differs from the expected article")
                leaf = alternate["prediction"]
                can_recover = (baseline["status"] == "needs_review" and alternate["status"] == "classified"
                               and leaf in baseline["candidates"] and leaf in alternate["candidates"])
                counts["eligible_for_evidence_check"] += can_recover
                if can_recover and gate.supports(item, leaf):
                    language = classifier.catalog.language("nl-NL", leaf)
                    if not language:
                        raise ValueError("Candidate leaf lacks a valid description language")
                    structured = classifier.finish(item, "classified", None, classifier.catalog.result(leaf, language), "nl-NL")
                    status, label = predicted(structured)
                    challenger = {**alternate, "status": status, "prediction": label,
                                  "recorded_reference": True, "resolver": "typed_standard_gate",
                                  "latency_seconds": None, "model_seconds": None}
                    counts["supported_adapter_outcome"] += 1
                else:
                    challenger = {**baseline, "method": "challenger", "recorded_reference": True,
                                  "resolver": None, "latency_seconds": None, "model_seconds": None}
                    counts["baseline_outcome_retained"] += 1
                reference = {**baseline, "recorded_reference": True, "latency_seconds": None, "model_seconds": None}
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
    publish("Saved structured-evidence replay of both recorded scorers")


if __name__ == "__main__":
    main()
