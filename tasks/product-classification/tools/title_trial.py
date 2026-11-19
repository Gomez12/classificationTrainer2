"""Run one of the two timed iterations of the title-aware retrieval trial."""

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import replace
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import re
import sys
from time import monotonic, sleep

TASK = Path(__file__).resolve().parents[1]
ROOT = TASK.parents[1]
BUNDLE = TASK / "deliverables/agenttrained"
PROTOTYPE = TASK / "experiments/candidates/title-aware"
sys.path[:0] = [str(ROOT), str(BUNDLE)]

from framework.datasets.registry import read_jsonl
from framework.methodology.state import digest, read_json, write_json
from framework.reporting.html import render, table
from framework.experiments.runner import now
from runtime.classifier import Classifier
from runtime.ingest import Product, safe_parse


def load_search():
    module_path = PROTOTYPE / "title_search.py"
    spec = spec_from_file_location("runtime.title_search", module_path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.TitleSearch


def predicted(result):
    item = result["Classification"][0]
    payload = item["EzBaseClassification"]
    leaf = "/".join(payload[f"Classification{level}Id"] for level in range(1, 5)) if payload else None
    return item["Status"], leaf


def quality(cases):
    counts = Counter()
    for expected, appropriate, status, leaf, candidates in cases:
        counts["cases"] += 1
        counts[status] += 1
        if expected:
            counts["eligible"] += 1
            counts["eligible_classified"] += int(leaf is not None)
            counts["correct"] += int(leaf == expected)
            counts["shortlist_hits"] += int(expected in candidates)
            actual = leaf.split("/") if leaf else []
            hierarchy = expected.split("/")
            for level in (1, 2, 3):
                counts[f"level{level}_correct"] += actual[:level] == hierarchy[:level]
        else:
            counts["ambiguous"] += 1
            counts["appropriate_abstentions"] += int(status == "needs_review")
    return dict(counts)


def compat(rows):
    counts = Counter()
    for status, leaf, matches, model_seconds in rows:
        counts["cases"] += 1
        counts[status] += 1
        if leaf:
            counts["compatible"] += int(matches)
            counts["different_type"] += int(not matches)
    return dict(counts)


def save_page(path, progress):
    rows = []
    for run in progress["iterations"]:
        for method, item in run.get("metrics", {}).items():
            synthetic, audit, extra = (item.get(key, {}) for key in ("synthetic", "audit", "extra"))
            rows.append((run["iteration"], method, synthetic.get("cases", 0), synthetic.get("correct", 0),
                         audit.get("cases", 0), audit.get("compatible", 0), audit.get("different_type", 0),
                         extra.get("cases", 0)))
    parts = [
        ("Session", table(("Field", "Current value"), [
            ("Status", progress["status"]), ("Work", progress["phase"]),
            ("Budget", "Two consecutive 15-minute iterations"),
            ("Updated (UTC)", progress["updated_at"]),
            ("Iteration 1 decision", progress.get("selection", "Pending")),
        ])),
        ("Measurements", table(("Iteration", "Variant", "Synthetic cases", "Synthetic exact",
                                "Audit cases", "Type compatible", "Different type", "Extra samples"), rows)),
        ("Interpretation", "<p>Synthetic exact matches measure the frozen synthetic labels. "
                           "The sampled supplier files are reviewed for broad product type only. "
                           "The supplier audit has no independently verified leaf labels.</p>"),
    ]
    if progress.get("decision"):
        parts.append(("Decision", table(("Measure", "Outcome"), [
            ("Experimental candidate", progress["decision"]["candidate"]),
            ("Holdout gate", progress["decision"]["status"]),
            ("Stable release", "Unchanged"),
        ])))
    tmp = path.with_suffix(".html.tmp")
    render(tmp, "Teacher session · title-aware product retrieval", "Progress of the two-iteration improvement trial.", parts)
    if progress["status"] == "running":
        tmp.write_text(tmp.read_text().replace("<title>", "<meta http-equiv='refresh' content='10'><title>", 1))
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iteration", type=int, choices=(1, 2), required=True)
    parser.add_argument("--session", required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    work = ROOT / ".artifacts" / args.session
    progress_path = work / "progress.json"
    progress = read_json(progress_path)
    report = TASK / "deliverables/CurrentState" / f"session-{args.session}.html"
    methods = ["baseline", "titles", "guarded"] if args.iteration == 1 else ["baseline", progress["selection"]]
    methods = list(dict.fromkeys(methods))
    if len(methods) == 1:
        methods.append("guarded")
    current = {"iteration": args.iteration, "started_at": now(), "metrics": {},
               "methods": methods, "window_seconds": 900, "status": "running"}
    progress["iterations"].append(current)
    values = {method: defaultdict(list) for method in methods}
    last = 0.0

    def checkpoint(phase, force=False):
        nonlocal last
        if force or monotonic() - last > 10:
            last = monotonic()
            current["metrics"] = {
                method: {"synthetic": quality(v["synthetic"]), "audit": compat(v["audit"]),
                         "extra": {"cases": len(v["extra"]), **Counter(v["extra"])}}
                for method, v in values.items()
            }
            progress.update(phase=phase, updated_at=now())
            write_json(progress_path, progress)
            save_page(report, progress)

    checkpoint(f"Iteration {args.iteration} loading the local model", True)
    classifier = Classifier(BUNDLE, args.model_dir)
    classifier.warm()
    base = classifier.search
    title_search = load_search()
    search = {"baseline": base, "titles": title_search(classifier.catalog, base),
              "guarded": title_search(classifier.catalog, base, required_head=True)}

    def run(method, product):
        classifier.search = search[method]
        result, diagnostics = classifier.classify(product)
        status, leaf = predicted(result)
        if leaf and leaf not in classifier.catalog.leaves:
            raise ValueError("A prediction is absent from the pinned catalog")
        return status, leaf, diagnostics

    benchmark = (
        "v1.jsonl" if args.iteration == 1 else "confirmation-v1.jsonl"
    )
    synthetic = TASK / "datasets/checkdata/goldensynthetic" / benchmark
    for row in read_jsonl(synthetic):
        if monotonic() >= args.deadline - 15:
            break
        product = next(safe_parse(json.dumps(row["input"]).encode(), "synthetic.json", ".json"))
        for method in methods:
            status, leaf, info = run(method, product)
            values[method]["synthetic"].append((row["expected"], leaf == row["expected"], status, leaf, info["candidates"]))
        checkpoint(f"Iteration {args.iteration} evaluating {benchmark}")
    source = ROOT / ".artifacts/dirty-inputs-20261118/classified-records.jsonl"
    stored = read_json(TASK / "experiments/evaluations/dirty-inputs-20261118.json")
    if stored["runtime_artifact"]["sha256"] != digest(source):
        raise ValueError("Replay inputs differ from the preceding experiment")
    replay = {
        (row["result"]["Source"]["File"], str(row["sample_order"])): row for row in read_jsonl(source)
    }

    def product_of(row):
        result = row["result"]
        return Product(result["Source"]["File"], result["Source"]["Locator"], result["ProductId"],
                       result["SupplierId"], row["evidence"], result["InputLanguage"])

    def audit_matches(leaf, pattern):
        if leaf is None:
            return False
        return any(re.search(pattern, label, re.I) for language, label in classifier.catalog.nodes[leaf].items()
                   if language in {"nl-NL", "en"})

    with (PROTOTYPE / "audit.tsv").open(encoding="utf-8") as stream:
        audit = list(csv.DictReader(stream, delimiter="\t"))
    seen = {(row["file"], row["group_position"]) for row in audit}
    for row in audit:
        if int(row["iteration"]) != args.iteration:
            continue
        if monotonic() >= args.deadline - 15:
            break
        prior = replay[row["file"], row["group_position"]]
        for method in methods:
            if method == "baseline":
                status, leaf = predicted(prior["result"])
                duration = prior["model_seconds"]
            else:
                status, leaf, info = run(method, product_of(prior))
                duration = info["model_seconds"]
            values[method]["audit"].append((status, leaf, audit_matches(leaf, row["accepted_leaf_pattern"]), duration))
        checkpoint(f"Iteration {args.iteration} checking product types")
    remaining = []
    for key, row in replay.items():
        marker = hashlib.sha256(repr(key).encode()).digest()
        if key not in seen and int(key[1]) not in {2, 6, 10, 14, 16} and (marker[0] % 2) + 1 == args.iteration:
            remaining.append((marker, row))
    exploration_method = "titles" if args.iteration == 1 else methods[-1]
    for _, row in sorted(remaining, key=lambda item: item[0]):
        if monotonic() >= args.deadline - 15:
            break
        baseline_status, _ = predicted(row["result"])
        new_status, _, _ = run(exploration_method, product_of(row))
        values["baseline"]["extra"].append(baseline_status)
        values[exploration_method]["extra"].append(new_status)
        checkpoint(f"Iteration {args.iteration} measuring coverage on additional supplier groups")
    current.update(status="measured", measurement_finished_at=now())
    checkpoint(f"Iteration {args.iteration} measurements saved", True)
    sleep(max(0.0, args.deadline - monotonic() - 1.0))


if __name__ == "__main__":
    main()
