"""Check shortlist IDs and scores across independent hash-seeded processes."""

import argparse
from datetime import datetime, timedelta, timezone
from importlib import import_module
import os
from pathlib import Path
from resource import RUSAGE_CHILDREN, getrusage
import subprocess
import sys
from statistics import median
from time import monotonic, perf_counter

from archive_trial import reader
from breadth_trial import load_panel
from framework.experiments.runner import now
from framework.methodology.state import digest, identifier, read_json, write_json
from framework.release_management.releases import verify
from long_trial import ROOT, TASK, page


SIDES = ("reference", "challenger")


def compare_runtime(spec, side):
    descriptor = spec[side]
    bundle = ROOT / ".artifacts/releases/product-classification" / identifier(descriptor["release"])
    if digest(bundle / "manifest.json") != descriptor["manifest_sha256"]:
        raise ValueError("An experimental runtime fingerprint changed")
    manifest = verify(bundle)
    package = f"retrieval_stability_{side}_runtime"
    parse = reader(bundle, package)
    runtime = import_module(f"{package}.classifier")
    engine = runtime.Classifier(bundle, method="lexical-v2")
    engine.warm()
    if engine.catalog.version != spec["catalog_version"]:
        raise ValueError("The compared runners must use the pinned catalog")
    retrieval_type = import_module(f"{package}.xml_context_search").XMLContextSearch
    return manifest, parse, engine, retrieval_type(engine.search, "xml_rank_article_fields")


def measure(spec, folder):
    loaded = {side: compare_runtime(spec, side) for side in SIDES}
    manifest, parse, engine, _ = loaded["reference"]
    records = []
    for name, panel in spec["panels"].items():
        rows, products = load_panel(panel, spec["sample_seed"], parse, engine, manifest, folder)
        if len(rows) != panel["count"]:
            raise ValueError("The configured panel count changed")
        for row in rows:
            leaf = row["expected"]
            if not leaf:
                continue
            product = products[row["id"]]
            result = {"panel": name, "id": row["id"], "expected": leaf, "retrieval_seconds": {}}
            for side, (_, _, runtime, retrieval) in loaded.items():
                started = perf_counter()
                rank = retrieval.retrieve_product(product, runtime.config["hybrid_limit"])
                result["retrieval_seconds"][side] = perf_counter() - started
                if any(path not in runtime.catalog.nodes or path.count("/") != 3 for path, _ in rank):
                    raise ValueError("An evaluated candidate is outside the catalog")
                result[side] = rank
            records.append(result)
    return records


def codes(ranked):
    return [leaf for leaf, _ in ranked]


def outcome_counts(records, previous):
    current = {(row["panel"], row["id"], row["expected"]): row for row in records}
    first = {(row["panel"], row["id"], row["expected"]): row for row in previous}
    if current.keys() != first.keys() or len(current) != len(records):
        raise ValueError("Hash-seed workers compared different articles or duplicate identities")
    scopes = {}
    for key, after in current.items():
        scope = scopes.setdefault(key[0], {side: {"cases": 0, "exact_offered": 0, "changed_order": 0,
                                                 "changed_scores_or_order": 0} for side in SIDES})
        for side in SIDES:
            row = scope[side]
            selection, original = after[side], first[key][side]
            row["cases"] += 1
            row["exact_offered"] += after["expected"] in codes(selection)
            row["changed_order"] += codes(selection) != codes(original)
            row["changed_scores_or_order"] += selection != original
    for name, scope in scopes.items():
        panel_records = [row for row in records if row["panel"] == name]
        for side in SIDES:
            scope[side]["median_retrieval_seconds"] = median(row["retrieval_seconds"][side] for row in panel_records)
    return scopes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    parser.add_argument("--seed-worker", type=int)
    args = parser.parse_args()
    spec = read_json(args.spec)
    folder, number = args.spec.parent, spec["round"]
    if args.seed_worker is not None:
        if os.environ.get("PYTHONHASHSEED") != str(args.seed_worker):
            raise ValueError("A seed comparison requires a fresh Python process")
        result = measure(spec, folder)
        write_json(folder / f"rank-stability-{number:02}-{args.seed_worker}.json", result)
        return

    progress = read_json(folder / "progress.json")
    report = TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html"
    wall = datetime.fromisoformat(spec["wall_deadline"]) - timedelta(seconds=15)
    result = {"round": number, "hypothesis": spec["hypothesis"], "status": "running", "started_at": now(),
              "device": "cpu", "metrics": {}, "hash_seed_results": {}, "run_artifacts": {}}

    def publish(phase):
        size = getrusage(RUSAGE_CHILDREN).ru_maxrss
        result.update(phase=phase, updated_at=now(),
                      peak_process_rss_bytes=size * (1 if sys.platform == "darwin" else 1024))
        write_json(folder / f"result-{number:02}.json", result)
        page(report, progress, result)

    first = None
    seeds = spec["hash_seeds"]
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError("Prescribe two or more distinct interpreter hash seeds")
    for seed in seeds:
        remaining = min(args.deadline - monotonic() - 15, (wall - datetime.now(timezone.utc)).total_seconds())
        if remaining <= 1:
            break
        publish(f"Measuring the same shortlists with Python hash seed {seed}")
        command = [sys.executable, "-B", str(Path(__file__).resolve()), "--spec", str(args.spec), "--model-dir",
                   str(args.model_dir), "--deadline", str(args.deadline), "--seed-worker", str(seed)]
        try:
            subprocess.run(command, env={**os.environ, "PYTHONHASHSEED": str(seed)}, check=True, timeout=remaining)
        except subprocess.TimeoutExpired:
            break
        path = folder / f"rank-stability-{number:02}-{seed}.json"
        records = read_json(path)
        if first is None:
            first = records
        result["hash_seed_results"][str(seed)] = outcome_counts(records, first)
        result["run_artifacts"][str(seed)] = {"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)}
        publish(f"Saved vocabulary ranking comparison for hash seed {seed}")
    complete = len(result["hash_seed_results"]) == len(seeds)
    result.update(status="measured" if complete else "partial", finished_at=now())
    publish("Saved independent-process shortlist stability results")


if __name__ == "__main__":
    main()
