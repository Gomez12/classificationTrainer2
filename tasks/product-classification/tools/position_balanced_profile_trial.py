"""Attribute the measured cost of the position-balanced package on real product data."""

import argparse
from collections import Counter, defaultdict
from importlib import import_module
import json
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from statistics import median
import sys
from time import monotonic

from archive_trial import reader
from breadth_trial import load_panel
from framework.datasets.registry import read_jsonl
from framework.experiments.runner import now
from framework.methodology.state import ROOT, digest, read_json, write_json
from framework.release_management.releases import verify
from long_trial import TASK, page
from title_trial import predicted


def shared_prefix(left, right):
    left, right = left[0].tolist(), right[0].tolist()
    return next((i for i, (a, b) in enumerate(zip(left, right)) if a != b), min(len(left), len(right)))


class Measurement:
    def __init__(self, classifier, role):
        self.classifier = classifier
        self.stages = {}
        self.tokens = defaultdict(list)
        self.stage = None
        self.record_calls(classifier, "series_search", "primary_retrieval")
        self.record_calls(role, "search", "alternative_retrieval")
        original_classify = classifier._classify
        original_encode = classifier.model.encode
        original_score = role.scorer
        original_template = classifier.model.tokenizer.apply_chat_template

        def score(conversation, count):
            self.stage = "comparison"
            try:
                return original_score(conversation, count)
            finally:
                self.stage = None

        def template(*args, **kwargs):
            data = original_template(*args, **kwargs)
            if self.stage == "comparison" and kwargs.get("continue_final_message"):
                self.tokens["comparison"].append(data["input_ids"])
            return data

        def encode(conversation):
            data = original_encode(conversation)
            if self.stage is not None:
                self.tokens[self.stage].append(data["input_ids"])
            return data

        def classify(product, requested, search_override=None):
            self.stage = "primary" if search_override is None else "alternative"
            try:
                start = monotonic()
                result, diagnostics = original_classify(product, requested, search_override)
                self.stages[self.stage] = {"seconds": monotonic() - start,
                                           "model": diagnostics["model_seconds"]}
                return result, diagnostics
            finally:
                self.stage = None

        classifier._classify = classify
        classifier.model.encode = encode
        classifier.model.tokenizer.apply_chat_template = template
        role.scorer = score

    def record_calls(self, owner, field, name):
        search = getattr(owner, field)
        retrieve = search.retrieve_product

        def measured(*args):
            start = monotonic()
            value = retrieve(*args)
            self.stages[name] = {"seconds": monotonic() - start}
            return value

        search.retrieve_product = measured

    def classify(self, product):
        self.stages.clear()
        self.tokens.clear()
        result, info = self.classifier.classify(product)
        first = self.tokens["primary"]
        second = self.tokens["alternative"]
        comparison = self.tokens["comparison"]
        shared = {}
        if first and second:
            shared["shortlists"] = shared_prefix(first[0], second[0])
            shared["shortlist_minimum"] = min(first[0].shape[-1], second[0].shape[-1])
        if len(comparison) == 2:
            shared["answer_orders"] = shared_prefix(*comparison)
            shared["answer_order_minimum"] = min(value.shape[-1] for value in comparison)
        return result, info, dict(self.stages), shared


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    spec = read_json(args.spec)
    folder, number = args.spec.parent, spec["round"]
    session = read_json(folder / "progress.json")
    path = TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html"
    descriptor = spec["profile_package"]
    bundle = (ROOT / descriptor["path"]).resolve()
    if (not bundle.is_relative_to(ROOT / ".artifacts/releases/product-classification")
            or digest(bundle / "manifest.json") != descriptor["manifest_sha256"]):
        raise ValueError("The profiling package differs from the verified runtime")
    manifest = verify(bundle)
    audit_descriptor = spec["benchmark_receipt"]
    audit_path = TASK / audit_descriptor["path"]
    if digest(audit_path) != audit_descriptor["sha256"]:
        raise ValueError("The measured benchmark receipt changed before profiling")
    benchmark = read_json(audit_path)
    if benchmark["challenger"] != descriptor:
        raise ValueError("The measured benchmark has a different candidate package")
    historical_outputs = {}
    for trace in benchmark["source_traces"].values():
        trace_path = (ROOT / trace["path"]).resolve()
        if not trace_path.is_relative_to(folder) or digest(trace_path) != trace["sha256"]:
            raise ValueError("The measured benchmark evidence changed")
        for row in read_jsonl(trace_path):
            if row["method"] == "challenger":
                historical_outputs[row["suite"], row["id"]] = row["status"], row["prediction"]
    prefix = "position_balanced_profile_runtime"
    parse = reader(bundle, prefix)
    engine = import_module(f"{prefix}.classifier").Classifier(bundle, args.model_dir)
    engine.warm()
    engine.series_search = import_module(f"{prefix}.machine_function_search").MachineFunctionSearch(
        engine.catalog, engine.search)
    engine.role_comparison = import_module(f"{prefix}.role_comparison").RoleComparison(engine)
    profiler = Measurement(engine, engine.role_comparison)
    timing, tokens = defaultdict(list), defaultdict(list)
    counts = Counter()
    result = {"round": number, "hypothesis": spec["hypothesis"], "status": "running", "started_at": now(),
              "metrics": {}, "standalone_bundle": descriptor, "device": engine.model.device,
              "release_eligible": False}

    def publish(phase):
        result.update(phase=phase, updated_at=now(), profile={"counts": counts,
                      "median_seconds": {name: median(values) for name, values in timing.items()},
                      "shared_tokens": {name: median(values) for name, values in tokens.items()}},
                      peak_process_rss_bytes=getrusage(RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024))
        write_json(folder / f"result-{number:02}.json", result)
        page(path, session, result)

    publish("Profiling the two shortlist passes and two-order comparison")
    checkpoint = monotonic()
    with (folder / f"diagnostics-{number:02}.jsonl").open("x", encoding="utf-8") as output:
        for panel, goal in spec["panels"].items():
            rows, products = load_panel(goal, spec["sample_seed"], parse, engine, manifest, folder)
            for row in rows:
                if monotonic() >= args.deadline - 15:
                    result["status"] = "partial"
                    publish("Recorded complete article profiles before the review boundary")
                    return
                classification, info, stages, overlap = profiler.classify(products[row["id"]])
                status, leaf = predicted(classification)
                counts["products"] += 1
                counts[status] += 1
                counts["matches_benchmark"] += historical_outputs[panel, row["id"]] == (status, leaf)
                for stage, value in stages.items():
                    for metric, seconds in value.items():
                        if seconds is not None:
                            timing[f"{stage}_{metric}"].append(seconds)
                timing["article"].append(info["seconds"])
                comparison = info.get("role_comparison", {})
                if comparison.get("attempted"):
                    timing["paired_model"].append(comparison["pair_model_seconds"])
                counts["alternative_calls"] += "alternative" in stages
                counts["comparison_calls"] += comparison.get("attempted", False)
                counts["comparison_unavailable"] += comparison.get("unavailable", False)
                for name, value in overlap.items():
                    tokens[name].append(value)
                for len_name, shared_name in (("shortlist", "shortlists"), ("answer_order", "answer_orders")):
                    if shared_name in overlap:
                        tokens[f"{len_name}_fraction"].append(overlap[shared_name] / overlap[f"{len_name}_minimum"])
                output.write(json.dumps({"suite": panel, "id": row["id"], "status": status, "prediction": leaf,
                                         "timings": stages, "shared_tokens": overlap}) + "\n")
                if monotonic() - checkpoint >= 15:
                    checkpoint = monotonic()
                    output.flush()
                    publish(f"Profiled {counts['products']} classification calls on {engine.model.device}")
    result.update(status="measured", finished_at=now())
    publish("Saved complete shortlist, retrieval and pair-scoring timings")


if __name__ == "__main__":
    main()
