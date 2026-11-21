"""Measure cold setup against verified reuse of the same local model weights."""

import argparse
from collections import Counter
from datetime import datetime, timedelta, timezone
from importlib import import_module
import json
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
import sys
from time import monotonic, perf_counter

from archive_trial import reader
from breadth_trial import load_panel
from framework.experiments.runner import now
from framework.methodology.state import ROOT, digest, identifier, read_json, write_json
from framework.release_management.releases import verify
from long_trial import TASK, page
from title_trial import predicted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    spec = read_json(args.spec)
    folder, number = args.spec.parent, spec["round"]
    archive = read_json(folder / "progress.json")
    report = TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html"
    wall = datetime.fromisoformat(spec["wall_deadline"]) - timedelta(seconds=14)
    result = {"round": number, "hypothesis": spec["hypothesis"], "status": "running",
              "started_at": now(), "metrics": {}, "setup_seconds": {}}
    counters = Counter()

    def available():
        return monotonic() < args.deadline - 14 and datetime.now(timezone.utc) < wall

    def publish(phase):
        result.update(phase=phase, updated_at=now(), comparison=dict(counters),
                      peak_process_rss_bytes=getrusage(RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024))
        write_json(folder / f"result-{number:02}.json", result)
        page(report, archive, result)

    publish("Verifying the sealed runtime before the cold and warm comparison")
    bundle = ROOT / ".artifacts/releases/product-classification" / identifier(spec["bundle"])
    manifest = verify(bundle)
    fingerprint = digest(bundle / "manifest.json")
    if spec["reference"]["manifest_sha256"] != fingerprint or len(spec["panels"]) != 1:
        raise ValueError("The pinned model benchmark requires one official runtime and panel")
    package = "model_startup_runtime"
    read_file = reader(bundle, package)
    factory = import_module(f"{package}.classifier")
    start = perf_counter()
    cold = factory.Classifier(bundle, args.model_dir)
    cold.warm()
    result["setup_seconds"]["cold"] = perf_counter() - start

    start = perf_counter()
    warm = factory.Classifier(bundle, args.model_dir, cold.model.device)
    if warm.reference != cold.reference or warm.config != cold.config or cold.adapter is not None:
        raise ValueError("The warm initialization must use identical unadapted weights and configuration")
    warm.search = factory.ProductSearch(warm.catalog)
    warm.model = cold.model
    result["setup_seconds"]["reuse_weights"] = perf_counter() - start
    result["device"] = cold.model.device
    result["standalone_bundle"] = {"release_id": manifest["release_id"], "manifest_sha256": fingerprint,
                                    "path": str(bundle.relative_to(ROOT))}
    suite, panel = next(iter(spec["panels"].items()))
    rows, products = load_panel(panel, spec["sample_seed"], read_file, cold, manifest, folder)
    result["scope"] = {"records": len(rows), "groups": len({row["group"] for row in rows}),
                       "data_sha256": panel["native_review"]["sha256"], "panel": suite}
    diagnostic = folder / f"diagnostics-{number:02}.jsonl"
    publish("Comparing independent classifier instances with cold and reused model weights")
    with diagnostic.open("x", encoding="utf-8") as output:
        for offset, row in enumerate(rows):
            if not available():
                break
            engines = (("cold", cold), ("reuse_weights", warm))
            observed = {side: engine.classify(products[row["id"]])
                        for side, engine in (engines if offset % 2 == 0 else reversed(engines))}
            a, x = observed["cold"]
            b, y = observed["reuse_weights"]
            counters["paired"] += 1
            counters["identical_json"] += a == b
            counters["identical_ordered_candidates"] += x["candidates"] == y["candidates"]
            counters["cold_model_calls"] += x["model_seconds"] is not None
            counters["reuse_model_calls"] += y["model_seconds"] is not None
            counters["cold_article_seconds"] += x["seconds"]
            counters["reuse_article_seconds"] += y["seconds"]
            if any(predicted(result)[0] == "error" for result in (a, b)):
                raise ValueError("The paired model configuration did not produce valid outputs")
            output.write(json.dumps({"id": row["id"], "group": row["group"], "same_json": a == b,
                                     "same_candidates": x["candidates"] == y["candidates"],
                                     "cold": predicted(a), "reuse_weights": predicted(b)}) + "\n")
            output.flush()
            if counters["paired"] % 5 == 0:
                publish(f"Verified model reuse · {counters['paired']}/{len(rows)} cases")
    result["status"] = "measured" if counters["paired"] == len(rows) else "partial"
    publish("Saved measured setup times and paired output parity")


if __name__ == "__main__":
    main()
