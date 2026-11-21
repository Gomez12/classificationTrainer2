"""Attribute archived decisions to the standalone runtime's pre-model paths."""

import argparse
from collections import Counter, defaultdict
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
from framework.methodology.state import digest, identifier, read_json, write_json
from framework.release_management.releases import verify
from long_trial import ROOT, TASK, page
from title_trial import predicted


class TraceOnlyScorer:
    """Signal semantic invocation without loading weights or reporting a prediction."""

    def __init__(self, choices, abstain):
        self.choices, self.abstain = choices, abstain

    def choose(self, conversation, count):
        return {**dict.fromkeys(self.choices[:count], 0.0), self.abstain: 1000.0}, 0.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    spec = read_json(args.spec)
    folder, number = args.spec.parent, spec["round"]
    session = read_json(folder / "progress.json")
    report = TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html"
    wall = datetime.fromisoformat(spec["wall_deadline"]) - timedelta(seconds=15)
    current = {"round": number, "hypothesis": spec["hypothesis"], "status": "running", "started_at": now(),
               "metrics": {}, "device": "cpu", "panels": {}, "decision_routes": {}}
    last = 0.0

    def publish(phase, force=False):
        nonlocal last
        if not force and monotonic() - last < 10:
            return
        last = monotonic()
        current.update(phase=phase, updated_at=now(),
                       peak_process_rss_bytes=getrusage(RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024))
        write_json(folder / f"result-{number:02}.json", current)
        page(report, session, current)

    publish("Verifying the original runtime and reviewed prediction fingerprints", True)
    bundle = ROOT / ".artifacts/releases/product-classification" / identifier(spec["bundle"])
    manifest = verify(bundle)
    fingerprint = digest(bundle / "manifest.json")
    if fingerprint != spec["reference"]["manifest_sha256"]:
        raise ValueError("The standalone package differs from the reviewed decision tool")
    package = "decision_route_runtime"
    parse = reader(bundle, package)
    runtime = import_module(f"{package}.classifier")
    engine = runtime.Classifier(bundle)
    engine.search = runtime.ProductSearch(engine.catalog)
    engine.model = TraceOnlyScorer(runtime.CHOICES, runtime.ABSTAIN)
    raw = runtime.XMLContextSearch(engine.search, "xml_rank_article_fields")
    records = recorded_predictions(spec, fingerprint, spec["recorded_reference"]["device"])
    if set(records) != set(spec["panels"]):
        raise ValueError("Every route panel requires matching archived outcomes")
    current["standalone_bundle"] = {"release_id": manifest["release_id"], "path": bundle.relative_to(ROOT).as_posix(),
                                    "manifest_sha256": fingerprint}
    complete = True
    with (folder / f"diagnostics-{number:02}.jsonl").open("x", encoding="utf-8") as output:
        for name, panel in spec["panels"].items():
            rows, products = load_panel(panel, spec["sample_seed"], parse, engine, manifest, folder)
            if len(rows) != panel["count"]:
                raise ValueError("Route audit panel is incomplete")
            descriptor = current["panels"][name] = {"target": len(rows), "paired": 0, "label": panel["label"],
                "evidence_kind": "native provisional" if "native_review" in panel else "Golden Synthetic development"}
            counts = current["decision_routes"][name] = defaultdict(Counter)
            for row in rows:
                if monotonic() >= args.deadline - 15 or datetime.now(timezone.utc) >= wall:
                    complete = False
                    break
                product = products[row["id"]]
                saved = records[name][row["id"]]
                expected = row["expected"]
                if (expected, row["group"]) != (saved["expected"], saved["group"]):
                    raise ValueError("Archived decisions refer to a different label or group")
                result, info = engine.classify(product)
                if info["candidates"] != saved["candidates"]:
                    raise ValueError("The route and archived shortlist differ")
                status, prediction = predicted(result)
                anchor = next((key.removesuffix("_anchor") for key in info if key.endswith("_anchor")), None)
                called = info["model_seconds"] is not None
                if status == "error" or (not called and (status, prediction) != (saved["status"], saved["prediction"])):
                    raise ValueError("The intact pre-model path does not reproduce the archived outcome")
                reason = result["Classification"][0]["Reason"] or {}
                route = "semantic" if called else f"direct_{anchor}" if anchor else reason.get("Code", status)
                counter = counts[route]
                counter["cases"] += 1
                counter["eligible"] += bool(expected)
                counter["correct"] += bool(expected and saved["prediction"] == expected)
                counter["wrong_issued"] += bool(expected and saved["prediction"] and saved["prediction"] != expected)
                counter["unresolved"] += row.get("validation_status") == "unresolved"
                counter["review_controls"] += not expected and row.get("validation_status") != "unresolved"
                ranked = [leaf for leaf, _ in raw.retrieve_product(product, 8)] if anchor else []
                if anchor:
                    counter["issued_outside_raw_top8"] += prediction not in ranked
                    counter["miss_with_expected_in_raw_top8"] += bool(expected and prediction != expected and expected in ranked)
                output.write(json.dumps({"suite": name, "id": row["id"], "route": route, "expected": expected,
                    "recorded_prediction": saved["prediction"], "recorded_status": saved["status"],
                    "validation_status": row.get("validation_status"), "raw_top8_for_direct": ranked}, ensure_ascii=False) + "\n")
                descriptor["paired"] += 1
            output.flush()
            publish(f"Attributed the pre-model decision path for {name}", True)
            if not complete:
                break
    current.update(status="measured" if complete else "partial", finished_at=now())
    publish("Saved reproduced decision routes and direct-label disagreements", True)


if __name__ == "__main__":
    main()
