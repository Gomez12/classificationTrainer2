"""Measure catalog shortlist recall across paired development panels."""

import argparse
from collections import Counter
from datetime import datetime, timedelta, timezone
from importlib import import_module
import json
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from statistics import median
import sys
from tempfile import TemporaryDirectory
from time import monotonic, perf_counter

from archive_trial import reader
from build_native_candidate import ROOT, TASK
from build_tabular_candidate import build
from catalog_retrieval import CatalogRetrieval
from framework.datasets.registry import read_jsonl
from framework.experiments.runner import now
from framework.methodology.state import digest, read_json, write_json
from framework.release_management.releases import verify
from golden_inputs import supplier_products
from long_trial import page, select_synthetic_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    spec = read_json(args.spec)
    folder = args.spec.parent
    number = spec["round"]
    session = read_json(folder / "progress.json")
    report = TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html"
    wall_deadline = datetime.fromisoformat(spec["wall_deadline"])
    current = {"round": number, "hypothesis": spec["hypothesis"], "status": "running", "started_at": now(),
               "metrics": {}, "retrieval_metrics": {}, "retrieval_panels": {}}
    last_update = 0.0

    def available():
        return (monotonic() < args.deadline - 15
                and datetime.now(timezone.utc) < wall_deadline - timedelta(seconds=15))

    def checkpoint(phase, force=False):
        nonlocal last_update
        if not force and monotonic() - last_update < 8:
            return
        last_update = monotonic()
        current.update(phase=phase, updated_at=now(),
                       peak_process_rss_bytes=getrusage(RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024))
        write_json(folder / f"result-{number:02}.json", current)
        page(report, session, current)

    checkpoint("Building the verified lexical and fuzzy indexes", True)
    bundle = build()
    manifest = verify(bundle)
    parse = reader(bundle, "retrieval_trial_runtime")
    engine = import_module("retrieval_trial_runtime.classifier").Classifier(bundle, method="lexical-v2")
    engine.warm()
    modes = spec["retrieval_modes"]
    methods = {mode: CatalogRetrieval(engine.catalog, engine.search, mode) for mode in modes}
    complete = True
    with (folder / f"diagnostics-{number:02}.jsonl").open("x", encoding="utf-8") as output:
        for name, cfg in spec["panels"].items():
            file = TASK / "datasets/checkdata/goldensynthetic" / cfg["file"]
            if digest(file) != cfg["sha256"]:
                raise ValueError("Dataset fingerprint changed")
            rows = select_synthetic_rows(read_jsonl(file), cfg["count"], spec["sample_seed"])
            eligible = [row for row in rows if row["expected"]]
            if not eligible:
                raise ValueError("Retrieval requires at least one eligible outcome")
            panel = {"target": len(eligible), "paired": 0, "groups": len({row["group"] for row in eligible}),
                     "branches": len({row["expected"].split("/")[0] for row in eligible}), "sha256": cfg["sha256"]}
            current["retrieval_panels"][name] = panel
            counters = {mode: Counter() for mode in modes}
            times = {mode: [] for mode in modes}
            with TemporaryDirectory(dir=folder) as fixtures:
                products = supplier_products(eligible, Path(fixtures), parse)
            for row in eligible:
                if not available():
                    complete = False
                    break
                product = products[row["id"]]
                expected = row["expected"]
                family = expected.rsplit("/", 1)[0]
                for mode, method in methods.items():
                    started = perf_counter()
                    candidates = [leaf for leaf, _ in method.retrieve(product.evidence, 24, product.language)]
                    times[mode].append(perf_counter() - started)
                    counts = counters[mode]
                    counts["eligible"] += 1
                    for limit in (8, 12, 24):
                        counts[f"leaf_at_{limit}"] += expected in candidates[:limit]
                    counts["family_at_8"] += any(leaf.rsplit("/", 1)[0] == family for leaf in candidates[:8])
                    output.write(json.dumps({"suite": name, "method": mode, "id": row["id"],
                                             "expected": expected, "candidates": candidates}) + "\n")
                panel["paired"] += 1
                checkpoint(f"Measuring shortlist recall · {name} {panel['paired']}/{panel['target']}")
            current["retrieval_metrics"][name] = {
                mode: {**counts, "median_seconds": median(times[mode]) if times[mode] else None}
                for mode, counts in counters.items()
            }
            output.flush()
            checkpoint(f"Saved shortlist results for {name}", True)
            if not complete:
                break
    current.update(status="measured" if complete else "partial", finished_at=now())
    checkpoint("Saved paired shortlist recall and time measurements", True)


if __name__ == "__main__":
    main()
