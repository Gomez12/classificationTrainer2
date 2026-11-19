"""Compare the sealed semantic classifier with a two-slot fuzzy shortlist."""

import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
from datetime import datetime, timedelta, timezone
from importlib import import_module
import json
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from statistics import fmean, median
import sys
from tempfile import TemporaryDirectory
from time import monotonic

from archive_trial import reader
from adapter_trials import load_adapter
from build_archive_candidate import ROOT, TASK, build
from catalog_retrieval import CatalogRetrieval
from framework.datasets.registry import read_jsonl
from framework.experiments.runner import now
from framework.methodology.state import digest, identifier, read_json, write_json
from framework.release_management.releases import verify
from golden_inputs import supplier_products
from long_trial import page, select_synthetic_rows
from title_trial import predicted, quality


class FuzzyReserve:
    """Keep the leading lexical options and fill two tail slots from the fuzzy index."""

    def __init__(self, lexical, catalog):
        self.lexical = lexical
        self.catalog = catalog
        catalog.build_index(True)

    def retrieve(self, evidence, limit, language):
        baseline = self.lexical.retrieve(evidence, limit, language)
        if limit < 4 or len(baseline) != limit:
            return baseline
        used = {path for path, _ in baseline}
        alternatives = (path for path, _ in self.catalog.retrieve(evidence, limit * 3, fuzzy=True) if path not in used)
        return baseline[:-2] + [(next(alternatives, path), score) for path, score in baseline[-2:]]


def configured_arms(classifier, controls):
    search = classifier.search
    if not controls:
        return ({
            "reference": (search, classifier.config, classifier.instructions, False),
            "challenger": (FuzzyReserve(search, classifier.catalog), classifier.config, classifier.instructions, False),
        })
    arms = {}
    permitted = {"hybrid_limit", "minimum_retrieval_score", "minimum_model_margin", "fusion_lexical_weight",
                 "fusion_abstain_bias_cap", "fusion_abstain_bias_scale"}
    for name in ("reference", "challenger"):
        item = controls[name]
        overrides = item.get("overrides", {})
        if overrides.keys() - permitted:
            raise ValueError("Unrecognized experimental classifier settings")
        config = {**classifier.config, **overrides}
        if not 2 <= config["hybrid_limit"] <= 12:
            raise ValueError("Unsupported candidate count for LFM3 scoring")
        text = classifier.instructions
        if prompt := item.get("prompt"):
            source = (TASK / prompt["path"]).resolve()
            if not source.is_relative_to(TASK) or digest(source) != prompt["sha256"]:
                raise ValueError("Experimental prompt fingerprint changed")
            text = source.read_text(encoding="utf-8")
        candidate_search = CatalogRetrieval(classifier.catalog, search, item.get("retrieval_mode", "baseline"))
        arms[name] = candidate_search, config, text, item.get("adapted", False)
    return arms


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
               "metrics": {}, "panels": {}}
    measurements = defaultdict(lambda: defaultdict(list))
    latencies = defaultdict(list)
    calls = Counter()
    groups = defaultdict(lambda: defaultdict(list))
    breakdowns = defaultdict(lambda: defaultdict(list))
    last = 0.0

    def available():
        return (monotonic() < args.deadline - 18
                and datetime.now(timezone.utc) < wall_deadline - timedelta(seconds=18))

    def publish(phase, force=False):
        nonlocal last
        if not force and monotonic() - last < 10:
            return
        last = monotonic()
        current.update(phase=phase, updated_at=now(), panel_scores={
            name: {method: quality(values[name]) for method, values in measurements.items()}
            for name in spec["panels"]
        }, metrics={
            method: {
                "synthetic": quality(measurements[method]["breadth"]),
                "guard": quality(measurements[method]["guard"]),
                "synthetic_breakdowns": {name: quality(rows) for name, rows in breakdowns[method].items()},
                "group_weighted_exact": fmean(fmean(values) for values in groups[method].values()) if groups[method] else None,
                "median_latency_seconds": median(latencies[method]) if latencies[method] else None,
                "semantic_inferences": calls[method],
            } for method in ("reference", "challenger")
        })
        current["peak_process_rss_bytes"] = getrusage(RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
        write_json(folder / f"result-{number:02}.json", current)
        page(report, session, current)

    publish("Loading the verified model and the two retrieval policies", True)
    bundle = (ROOT / ".artifacts/releases/product-classification" / identifier(spec["bundle"])
              if spec.get("bundle") else build())
    manifest = verify(bundle)
    parse_file = reader(bundle, "breadth_trial_runtime")
    classifier_type = import_module("breadth_trial_runtime.classifier").Classifier
    classifier = classifier_type(bundle, args.model_dir)
    classifier.warm()
    adapter = spec.get("adapter")
    if adapter:
        classifier.model.model = load_adapter(ROOT, classifier.model.model, adapter)
        current["learned_adapter"] = adapter
    current["device"] = classifier.model.device
    current["standalone_bundle"] = {
        "release_id": manifest["release_id"], "path": bundle.relative_to(ROOT).as_posix(),
        "manifest_sha256": digest(bundle / "manifest.json"),
    }
    methods = configured_arms(classifier, spec.get("arm_policies"))
    if not adapter and any(arm[3] for arm in methods.values()):
        raise ValueError("An adapted arm requires a verified adapter")
    diagnostics = folder / f"diagnostics-{number:02}.jsonl"
    all_paired = True
    with diagnostics.open("x", encoding="utf-8") as output:
        for suite, panel in spec["panels"].items():
            dataset = TASK / "datasets/checkdata/goldensynthetic" / panel["file"]
            if digest(dataset) != panel["sha256"]:
                raise ValueError("The predeclared dataset differs from its fingerprint")
            rows = select_synthetic_rows(read_jsonl(dataset), panel["count"], spec["sample_seed"])
            if len(rows) != panel["count"]:
                raise ValueError("The evaluation panel is smaller than predeclared")
            current["panels"][suite] = {
                "target": len(rows), "paired": 0, "dataset_sha256": panel["sha256"],
                "label": panel.get("label", "New breadth panel" if suite == "breadth" else "Development guard"),
                "groups": len({row["group"] for row in rows}),
                "families": len({row["expected"].rsplit("/", 1)[0] for row in rows if row["expected"]}),
                "branches": len({row["expected"].split("/", 1)[0] for row in rows if row["expected"]}),
            }
            with TemporaryDirectory(dir=folder) as fixtures:
                products = supplier_products(rows, Path(fixtures), parse_file)
            for row in rows:
                if not available():
                    all_paired = False
                    break
                product = products[row["id"]]
                expected = row["expected"]
                if expected and (expected not in classifier.catalog.nodes or expected.count("/") != 3):
                    raise ValueError("An expected label falls outside the pinned catalog")
                for method, (search, config, instructions, adapted) in methods.items():
                    classifier.search, classifier.config, classifier.instructions = search, config, instructions
                    context = classifier.model.model.disable_adapter() if adapter and not adapted else nullcontext()
                    with context:
                        result, info = classifier.classify(product)
                    status, leaf = predicted(result)
                    if result["ProductId"] != row["id"] or result["Source"]["Locator"] != product.location:
                        raise ValueError("The classifier changed the product identity or locator")
                    if leaf and leaf not in classifier.catalog.nodes:
                        raise ValueError("A prediction falls outside the pinned catalog")
                    measure = (expected, leaf == expected, status, leaf, info["candidates"])
                    measurements[method][suite].append(measure)
                    latencies[method].append(info["seconds"])
                    calls[method] += info["model_seconds"] is not None
                    if suite == "breadth":
                        breakdowns[method][row["segment"]].append(measure)
                        if expected:
                            groups[method][row["group"]].append(leaf == expected)
                    output.write(json.dumps({
                        "suite": suite, "method": method, "id": row["id"], "expected": expected, "prediction": leaf,
                        "group": row["group"], "language": row.get("language"), "segment": row.get("segment"),
                        "status": status, "candidates": info["candidates"], "latency_seconds": info["seconds"],
                        "model_seconds": info["model_seconds"], "margin": info.get("margin"),
                    }, ensure_ascii=False) + "\n")
                current["panels"][suite]["paired"] += 1
                publish(f"Paired {suite} evaluation · {current['panels'][suite]['paired']}/{len(rows)}")
            output.flush()
            if not all_paired:
                break
    current.update(status="measured" if all_paired else "partial", finished_at=now())
    publish("Saved paired breadth and regression measurements", True)


if __name__ == "__main__":
    main()
