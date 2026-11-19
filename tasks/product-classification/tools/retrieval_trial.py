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
from time import monotonic, perf_counter

from archive_trial import reader
from breadth_trial import load_panel
from build_native_candidate import ROOT, TASK
from build_tabular_candidate import build
from framework.experiments.runner import now
from framework.methodology.state import identifier, read_json, write_json
from framework.release_management.releases import verify
from long_trial import page
from query_reformulation import QUERY_MODES, QueryReformulation, ReformulatedSearch
from role_retrieval import PROTECTED_COUNTS, RoleRetrieval
from title_retrieval import search_view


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

    checkpoint("Building indexes from the verified catalog", True)
    bundle = (ROOT / ".artifacts/releases/product-classification" / identifier(spec["bundle"])
              if spec.get("bundle") else build())
    manifest = verify(bundle)
    parse = reader(bundle, "retrieval_trial_runtime")
    modes = spec["retrieval_modes"]
    use_query = bool(QUERY_MODES.intersection(modes))
    factory = import_module("retrieval_trial_runtime.classifier").Classifier
    engine = factory(bundle, args.model_dir, method="semantic-fusion") if use_query else factory(bundle, method="lexical-v2")
    engine.warm()
    reformulation = QueryReformulation(engine.model, engine.search) if use_query else None
    if reformulation:
        current["device"] = engine.model.device
    role_search = (RoleRetrieval(engine.catalog, engine.search, "role_chars")
                   if PROTECTED_COUNTS.keys() & set(modes) else None)
    methods = {mode: (ReformulatedSearch(reformulation, mode) if mode in QUERY_MODES
                      else search_view(engine.catalog, engine.search, mode, role_search)) for mode in modes}
    complete = True
    with (folder / f"diagnostics-{number:02}.jsonl").open("x", encoding="utf-8") as output:
        for name, cfg in spec["panels"].items():
            rows, products = load_panel(cfg, spec["sample_seed"], parse, engine, manifest, folder)
            if len(rows) != cfg["count"]:
                raise ValueError("The evaluation panel is smaller than predeclared")
            eligible = [row for row in rows if row["expected"]]
            if not eligible:
                raise ValueError("Retrieval requires at least one eligible outcome")
            panel = {"target": len(eligible), "paired": 0, "groups": len({row["group"] for row in eligible}),
                     "branches": len({row["expected"].split("/")[0] for row in eligible}),
                     "evidence_kind": "native provisional" if cfg.get("native_review") else "synthetic development",
                     "sha256": cfg.get("native_review", cfg)["sha256"]}
            current["retrieval_panels"][name] = panel
            counters = {mode: Counter() for mode in modes}
            times = {mode: [] for mode in modes}
            generation_times = []
            for row in eligible:
                if not available():
                    complete = False
                    break
                product = products[row["id"]]
                expected = row["expected"]
                family = expected.rsplit("/", 1)[0]
                for mode, method in methods.items():
                    started = perf_counter()
                    lists = {limit: method.retrieve(product.evidence, limit, product.language) for limit in (8, 12, 24)}
                    candidates = [leaf for leaf, _ in lists[8]]
                    times[mode].append(perf_counter() - started)
                    counts = counters[mode]
                    counts["eligible"] += 1
                    for limit, ranked in lists.items():
                        counts[f"leaf_at_{limit}"] += any(leaf == expected for leaf, _ in ranked)
                    counts["family_at_8"] += any(leaf.rsplit("/", 1)[0] == family for leaf in candidates[:8])
                    query = reformulation.query(product.evidence)[0] if mode in QUERY_MODES else None
                    output.write(json.dumps({"suite": name, "method": mode, "id": row["id"],
                                             "expected": expected, "candidates": candidates,
                                             "query": query,
                                             "candidate_counts": {limit: len(ranked) for limit, ranked in lists.items()}}) + "\n")
                if reformulation:
                    query, seconds = reformulation.query(product.evidence)
                    generation_times.append(seconds)
                    panel["nonempty_reformulations"] = panel.get("nonempty_reformulations", 0) + bool(query)
                panel["paired"] += 1
                checkpoint(f"Measuring shortlist recall · {name} {panel['paired']}/{panel['target']}")
            current["retrieval_metrics"][name] = {
                mode: {**counts, "median_seconds": median(times[mode]) if times[mode] else None}
                for mode, counts in counters.items()
            }
            if generation_times:
                panel["median_generation_seconds"] = median(generation_times)
            output.flush()
            checkpoint(f"Saved shortlist results for {name}", True)
            if not complete:
                break
    current.update(status="measured" if complete else "partial", finished_at=now())
    checkpoint("Saved paired shortlist recall and time measurements", True)


if __name__ == "__main__":
    main()
