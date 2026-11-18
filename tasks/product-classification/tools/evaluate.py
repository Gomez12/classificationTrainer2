"""Evaluate retrieval, semantic reranking, abstention and resource use."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from statistics import median
import sys
from time import perf_counter

TASK = Path(__file__).resolve().parents[1]
ROOT = TASK.parents[1]
BUNDLE = TASK / "deliverables/agenttrained"
sys.path[:0] = [str(ROOT), str(BUNDLE)]
from framework.datasets.registry import read_jsonl
from framework.evaluation.metrics import rate
from framework.methodology.state import digest, read_json, write_json
from runtime.classifier import Classifier
from runtime.ingest import safe_parse


DEVELOPMENT = TASK / "datasets/checkdata/goldensynthetic/v1.jsonl"


def quality(rows):
    eligible = [row for row in rows if row["expected"]]
    issued = [row for row in eligible if row["prediction"]]
    unsupported = [row for row in rows if not row["expected"]]
    correct = sum(row["expected"] == row["prediction"] for row in issued)
    return {
        "cases": len(rows),
        "level4_exact_match": rate(correct, len(issued)),
        "coverage": rate(len(issued), len(eligible)),
        "overall_correct": rate(correct, len(eligible)),
        "appropriate_abstention": rate(sum(row["status"] == "needs_review" for row in unsupported), len(unsupported)),
        "invalid_classification": rate(sum(not row["valid"] for row in rows), sum(bool(row["prediction"]) for row in rows)),
        "schema_valid": rate(len(rows), len(rows)),
        "top_k_recall": rate(sum(row["expected"] in row["candidates"] for row in eligible), len(eligible)),
        "hierarchical_accuracy": {
            str(depth): rate(sum(
                row["expected"].split("/")[:depth] == row["prediction"].split("/")[:depth]
                for row in issued
            ), len(issued))
            for depth in range(1, 5)
        },
        "statuses": dict(Counter(row["status"] for row in rows)),
    }


def collect(classifier, entries, reference_language):
    rows = []
    for entry in entries:
        raw = json.dumps(entry["input"], ensure_ascii=False).encode()
        product = next(safe_parse(raw, "benchmark.json", ".json"))
        result, details = classifier.classify(product, reference_language)
        item = result["Classification"][0]
        payload = item["EzBaseClassification"]
        leaf = "/".join(payload[f"Classification{level}Id"] for level in range(1, 5)) if payload else None
        rows.append({
            **details, "id": entry["id"], "expected": entry["expected"], "prediction": leaf,
            "status": item["Status"], "reason": item["Reason"],
            "valid": not leaf or (leaf in classifier.catalog.nodes
                                  and payload == classifier.catalog.result(leaf, payload["DescriptionLanguage"])),
            "language": entry["language"], "supplier": product.supplier_id or "unspecified",
            "format": "JSON", "completeness": entry["completeness"],
            "detected_language": product.language,
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("lexical", "fuzzy", "semantic-fuzzy", "semantic-adapted", "lexical-v2", "semantic-hybrid", "semantic-fusion"))
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--bundle", type=Path, default=BUNDLE)
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--dataset", type=Path, default=DEVELOPMENT)
    parser.add_argument("--split", choices=("development", "protected"), default="development")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.method == "semantic-adapted" and not args.adapter:
        parser.error("--adapter is required for semantic-adapted")
    entries = read_jsonl(args.dataset)
    input_count = len(entries)
    dataset_manifest = args.dataset.with_suffix(".manifest.json")
    dataset_hash = digest(args.dataset)
    if dataset_manifest.exists() and read_json(dataset_manifest)["sha256"] != dataset_hash:
        raise ValueError("Evaluation file differs from its registered dataset fingerprint")
    if args.split == "protected":
        entries = [entry for entry in entries if entry.get("label_status") == "verified" and entry.get("provenance")]
    elif any(entry.get("label_status") != "synthetic" for entry in entries):
        parser.error("The development split must be labeled synthetic")
    if not entries:
        parser.error(f"No eligible {args.split} records are available")
    start = perf_counter()
    classifier = Classifier(args.bundle, args.model_dir, args.device, method=args.method, adapter=args.adapter,
                            policy=args.policy)
    if any(entry["expected"] is not None and entry["expected"] not in classifier.catalog.leaves for entry in entries):
        raise ValueError("An evaluation label is absent from the selected catalogue snapshot")
    classifier.warm()
    warm_seconds = perf_counter() - start
    start = perf_counter()
    rows = collect(classifier, entries, "nl-NL")
    elapsed = perf_counter() - start
    seconds = sorted(row["seconds"] for row in rows)
    by_language, by_category, by_completeness, by_supplier = (defaultdict(list) for _ in range(4))
    for row in rows:
        by_language[row["language"]].append(row)
        by_category[row["expected"].split("/")[0] if row["expected"] else "ambiguous"].append(row)
        by_completeness[row["completeness"]].append(row)
        by_supplier[row["supplier"]].append(row)
    unit = 1 if sys.platform == "darwin" else 1024
    metrics = quality(rows)
    report = {
        "method": args.method, "catalog": classifier.catalog.version,
        "dataset_sha256": dataset_hash, "data_type": args.split,
        "excluded_records": input_count - len(entries),
        "model": classifier.reference["id"] if classifier.model else None,
        "adapter": args.adapter.name if args.adapter else None,
        "metrics": metrics,
        "breakdowns": {
            name: {group: quality(values) for group, values in sorted(groups.items())}
            for name, groups in (("language", by_language), ("top_category", by_category),
                                 ("completeness", by_completeness), ("supplier", by_supplier))
        },
        "resources": {
            "device": classifier.model.device if classifier.model else "cpu",
            "setup_seconds": warm_seconds, "elapsed_seconds": elapsed,
            "median_latency_seconds": median(seconds), "p95_latency_seconds": seconds[(len(seconds) * 95 - 1) // 100],
            "records_per_second": len(rows) / elapsed,
            "peak_process_rss_bytes": getrusage(RUSAGE_SELF).ru_maxrss * unit,
            "compute_cost": "Local hardware. Energy usage and monetary cost were not measured.",
        },
        "ablations": {},
    }
    if classifier.model:
        for threshold in (0, 0.5, 1, 1.5, 2, 3):
            copy = [
                {**row, "prediction": None, "status": "needs_review"}
                if row["prediction"] and row["margin"] < threshold else row for row in rows
            ]
            if threshold >= classifier.config["minimum_model_margin"]:
                report["ablations"][f"margin_at_least_{threshold}"] = quality(copy)
    if args.split == "development":
        report["records"] = rows
    write_json(args.output, report)
    print(json.dumps({"method": args.method, "metrics": metrics, "resources": report["resources"]}, indent=2))


if __name__ == "__main__":
    main()
