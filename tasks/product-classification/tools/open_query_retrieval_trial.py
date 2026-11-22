"""Measure whether a free sold-item phrase retrieves exact catalog leaves."""

import argparse
from collections import Counter
from contextlib import nullcontext
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from statistics import median
import sys
from time import monotonic

from adapter_trials import load_adapter, verified_adapter_directory
from archive_trial import reader
from breadth_trial import load_panel
from framework.datasets.registry import read_jsonl
from framework.experiments.runner import now
from framework.methodology.state import ROOT, digest, identifier, read_json, write_json
from framework.release_management.releases import verify
from long_trial import TASK, page
from query_reformulation import QueryReformulation


def paired_inputs(folder, archive, spec):
    for previous, names in spec["query_panels"].items():
        index = int(previous)
        run = archive["rounds"][index - 1]
        if run["status"] != "measured" or not run.get("teacher_review") or run["reference"] != spec["reference"]:
            raise ValueError("Expected a completed and reviewed matched baseline")
        config = read_json(TASK / "experiments/configs" / f"{identifier(spec['session'])}-{index:02}.json")
        descriptor = run["diagnostics"]
        file = (ROOT / descriptor["path"]).resolve()
        if not file.is_relative_to(folder.resolve()) or digest(file) != descriptor["sha256"]:
            raise ValueError("The archived exact classification changed")
        base = {(row["suite"], row["id"]): row for row in read_jsonl(file) if row["method"] == "reference"}
        for suite, quota in names.items():
            panel = config["panels"][suite]
            matches = [row for (name, _), row in base.items() if name == suite]
            if len(matches) != panel["count"] or not 1 <= quota <= len(matches):
                raise ValueError("The requested query test differs from the archived sample")
            ordered = sorted(matches, key=lambda row: sha256(
                f"{spec['sample_seed']}/{row['group']}/{row['id']}".encode()).digest())
            if panel.get("native_review"):
                unique = {}
                for case in ordered:
                    unique.setdefault(case["group"], case)
                ordered = list(unique.values())
            if quota > len(ordered):
                raise ValueError("The paired source does not contain enough distinct groups")
            yield suite, panel, config["sample_seed"], ordered[:quota]


def supplemented(original, order, width):
    kept = original[:max(1, width - 2)]
    additions = [path for path in order if path not in original][:2]
    return list(dict.fromkeys(kept + additions + original))[:width]


def recorded_queries(spec, archive, folder, device):
    number = spec.get("recorded_query_round")
    if number is None:
        return {}
    run = archive["rounds"][number - 1]
    previous = read_json(TASK / "experiments/configs" / f"{identifier(spec['session'])}-{number:02}.json")
    fields = ("reference", "catalog_version", "models", "query_panels", "sample_seed", "python_hash_seed")
    inputs = ("tools/query_reformulation.py", "tools/breadth_trial.py", "tools/golden_inputs.py",
              "tools/archive_trial.py", "tools/native_review.py")
    if (number >= spec["round"] or run["status"] != "measured" or not run.get("teacher_review")
            or run["device"] != device or any(previous[key] != spec[key] for key in fields)
            or any(previous["implementations"][key] != spec["implementations"][key] for key in inputs)):
        raise ValueError("The previous query decisions were measured on different inputs or hardware")
    descriptor = run["diagnostics"]
    trace = (ROOT / descriptor["path"]).resolve()
    if not trace.is_relative_to(folder.resolve()) or digest(trace) != descriptor["sha256"]:
        raise ValueError("The verified query trace has changed")
    rows = {(row["suite"], row["id"]): row for row in read_jsonl(trace)}
    if len(rows) != sum(sum(quotas.values()) for quotas in spec["query_panels"].values()):
        raise ValueError("Previously measured queries do not cover the requested scope")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True, type=Path)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--deadline", required=True, type=float)
    args = parser.parse_args()
    spec = read_json(args.spec)
    folder = args.spec.parent
    round_number = spec["round"]
    archive = read_json(folder / "progress.json")
    report = TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html"
    result = {"round": round_number, "hypothesis": spec["hypothesis"], "status": "running",
              "started_at": now(), "metrics": {}, "retrieval_panels": {}, "retrieval_metrics": {}, "release_eligible": False}
    durations = {}
    replayed = 0

    def publish(phase):
        scale = 1 if sys.platform == "darwin" else 1024
        result.update(phase=phase, updated_at=now(), peak_process_rss_bytes=scale * getrusage(RUSAGE_SELF).ru_maxrss,
                      replayed_query_decisions=replayed,
                      median_query_seconds={arm: median(times) for arm, times in durations.items() if times})
        write_json(folder / f"result-{round_number:02}.json", result)
        page(report, archive, result)

    publish("Verifying the archived comparison and the allowed local query models")
    bundle = ROOT / ".artifacts/releases/product-classification" / identifier(spec["bundle"])
    manifest = verify(bundle)
    if digest(bundle / "manifest.json") != spec["reference"]["manifest_sha256"]:
        raise ValueError("The catalog model package changed")
    package = "open_query_retrieval_runtime"
    parse = reader(bundle, package)
    classifier = import_module(f"{package}.classifier").Classifier(bundle, args.model_dir)
    classifier.warm()
    catalog, model = classifier.catalog, classifier.model
    leaves = set(catalog.leaves)
    model.model = load_adapter(ROOT, model.model, spec["query_adapter"])
    search = classifier.search
    cached = recorded_queries(spec, archive, folder, model.device)
    queries = {"fitted_query": QueryReformulation(model, search, nullcontext)}
    if not cached:
        queries["base_query"] = QueryReformulation(model, search, model.model.disable_adapter)
    else:
        result["recorded_query_round"] = spec["recorded_query_round"]
    additional = spec.get("comparison_query_adapters", {})
    for name, descriptor in additional.items():
        if name in {"base_query", "fitted_query", "prior_fit", "default", "sealed_reference"}:
            raise ValueError("Use a distinct named query adapter")
        path = verified_adapter_directory(ROOT, descriptor)
        model.model.load_adapter(path, identifier(name), local_files_only=True, is_trainable=False)
        queries[name] = QueryReformulation(model, search, nullcontext)
    result["device"] = model.device
    complete = True
    with (folder / f"diagnostics-{round_number:02}.jsonl").open("x", encoding="utf-8") as output:
        for suite, panel, sample_seed, cases in paired_inputs(folder, archive, spec):
            rows, products = load_panel(panel, sample_seed, parse, classifier, manifest, folder)
            dataset = {row["id"]: row for row in rows}
            positive = sum(bool(case["expected"]) for case in cases)
            inventory = {"target": len(cases), "paired": 0, "eligible": positive,
                         "groups": len({case["group"] for case in cases}),
                         "families": len({case["expected"].rsplit("/", 1)[0] for case in cases if case["expected"]}),
                         "evidence_kind": "native provisional" if panel.get("native_review") else panel["split"]}
            result["retrieval_panels"][suite] = inventory
            stats = {"sealed_reference": Counter(), **{arm: Counter() for arm in queries}}
            if cached:
                stats.update(base_query=Counter(), prior_fit=Counter())
            result["retrieval_metrics"][suite] = stats
            for case in cases:
                if monotonic() >= args.deadline - 25:
                    complete = False
                    break
                identity = case["id"]
                row = dataset[identity]
                product = products[identity]
                if (row["expected"], row["group"]) != (case["expected"], case["group"]):
                    raise ValueError("The archived reference and reconstructed product disagree")
                exact = row["expected"]
                family = exact.rsplit("/", 1)[0] if exact else None
                original = case["candidates"]
                observations = {}
                if cached:
                    prior = cached[suite, identity]
                    if (prior["group"], prior["expected"], prior["original"]) != (row["group"], exact, original):
                        raise ValueError("Previously measured phrases came from a different article or shortlist")
                    observations.update(base_query=prior["queries"]["base_query"],
                                        prior_fit=prior["queries"]["fitted_query"])
                    replayed += len(observations)
                for arm, explainer in queries.items():
                    model.model.set_adapter(arm if arm in additional else "default", inference_mode=True)
                    phrase, elapsed = explainer.query(product.evidence)
                    ordered = [path for path, _ in search.retrieve(phrase, 32, "en")] if phrase else []
                    if not set(ordered) <= leaves:
                        raise ValueError("The model query found an unregistered catalog leaf")
                    durations.setdefault(arm, []).append(elapsed)
                    reserve = supplemented(original, ordered, 8) if len(original) == 8 else original
                    additions = [path for path in ordered if path not in original][:4] if len(original) == 8 else []
                    observations[arm] = {"proposed": ordered[:12], "reserve": reserve,
                                         "expanded": original + additions, "query_seconds": elapsed,
                                         "nonempty_query": bool(phrase)}
                for arm, ranking in {"sealed_reference": {"reserve": original, "expanded": original}, **observations}.items():
                    counts = stats[arm]
                    counts["records"] += 1
                    counts["eligible"] += bool(exact)
                    counts["leaf_at_8"] += bool(exact and exact in ranking["reserve"])
                    counts["leaf_at_12"] += bool(exact and exact in ranking["expanded"])
                    counts["family_at_8"] += bool(family and family in {path.rsplit("/", 1)[0] for path in ranking["reserve"]})
                    counts["new_leaf_at_8"] += bool(exact and exact not in original and exact in ranking["reserve"])
                    counts["control_query"] += bool(not exact and row.get("validation_status") != "unresolved"
                                                    and ranking.get("nonempty_query"))
                    counts["original_hit_lost"] += bool(exact and exact in original and exact not in ranking["reserve"])
                inventory["paired"] += 1
                output.write(json.dumps({"suite": suite, "id": identity, "group": row["group"],
                                         "expected": exact, "original": original, "queries": observations}) + "\n")
                if inventory["paired"] % 4 == 0:
                    output.flush()
                    publish(f"Measured phrase-based catalog retrieval · {suite} · {inventory['paired']}/{len(cases)}")
            if not complete:
                break
    result.update(status="measured" if complete else "partial", finished_at=now())
    publish("Saved matched catalog recalls for base and trained query models")


if __name__ == "__main__":
    main()
