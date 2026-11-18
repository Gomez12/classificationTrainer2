"""Measure ingestion and model coverage on supplier files without using embedded labels."""

import argparse
from collections import Counter
import hashlib
from html import escape
from itertools import zip_longest
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from time import monotonic

TASK = Path(__file__).resolve().parents[1]
ROOT = TASK.parents[1]
BUNDLE = TASK / "deliverables/agenttrained"
sys.path[:0] = [str(ROOT), str(BUNDLE)]

from dirty_adapters import records
from framework.experiments.runner import now
from framework.methodology.state import digest, identifier, read_json, write_json
from framework.reporting.html import render, table
from runtime.archives import MAX_FILE
from runtime.classifier import Classifier
from runtime.ingest import safe_parse


def render_progress(path, progress):
    rows = []
    for name, entry in progress["files"].items():
        total = entry.get("bytes", 0)
        scanned = entry.get("scanned_bytes", 0)
        outcomes = entry.get("semantic", {})
        rows.append((name, f"{100 * min(total, scanned) / total:.1f}%" if total else "—",
                     entry.get("articles", "—"), entry.get("identified", "—"), entry.get("groups", "—"),
                     f"{sum(outcomes.values())}/{entry['sample']}" if "sample" in entry else "—",
                     outcomes.get("classified", "—"), outcomes.get("needs_review", "—")))
    meta = [
        ("Phase", progress["phase"]),
        ("Updated", progress["updated_at"]),
        ("Elapsed / budget", f"{progress['elapsed_seconds']:.0f} / {progress['budget_seconds']} seconds"),
        ("Catalog", progress["catalog_version"]),
    ]
    sections = [
        ("Progress", table(("Measure", "Value"), meta)),
        ("Supplier files", table(("File", "Scanned", "Articles", "Identified", "Groups",
                                  "Model sample", "Classified", "Needs review"), rows)),
        ("Measurement", "<p>Ingestion scans all three files. Inference uses one representative article per selected group. "
                        "Coverage means the fraction receiving a classification. Accuracy requires independently verified labels.</p>"),
    ]
    if progress.get("status") != "running":
        baseline_rows = [
            (name, entry.get("baseline_outputs", "—"), entry.get("baseline_identified", "—"),
             entry.get("articles", "—"), entry.get("identified", "—"))
            for name, entry in progress["files"].items()
        ]
        sections.append(("Ingestion comparison", table(("File", "Released outputs", "Released identified",
                                                        "Experimental records", "Experimental identified"), baseline_rows)))
        outcome_rows = []
        for name, entry in progress["files"].items():
            lexical, semantic = entry.get("lexical", {}), entry.get("semantic", {})
            outcome_rows.append((
                name, sum(semantic.values()), lexical.get("classified", 0), semantic.get("classified", 0),
                semantic.get("needs_review", 0), semantic.get("error", 0), entry.get("invalid_paths", 0),
                f"{entry.get('seconds', 0.0):.1f} s",
            ))
        sections.append(("Paired inference", table(("File", "Sample", "Lexical classified", "LFM3 classified",
                                                     "LFM3 review", "LFM3 errors", "Invalid paths", "Time"), outcome_rows)))
        if any("model_coverage" in item for item in progress["files"].values()):
            def fraction(numerator, denominator):
                return f"{numerator}/{denominator} ({numerator / denominator:.1%})" if denominator else "—"

            sections.append(("Coverage and agreement", table(("File", "LFM3 coverage", "Level-4 agreement when both issue", "Median latency", "P95"), [
                (name, fraction(item["semantic"].get("classified", 0), sum(item["semantic"].values())),
                 fraction(item["level4_agreement"], item["both_classified"]),
                 f"{item['median_latency_seconds']:.2f} s" if item["median_latency_seconds"] is not None else "—",
                 f"{item['p95_latency_seconds']:.2f} s" if item["p95_latency_seconds"] is not None else "—")
                for name, item in progress["files"].items()
            ]) + "<p><small>Agreement compares model and lexical predictions. It does not measure correctness.</small></p>"))
        if progress.get("review"):
            sections.append(("Manual spot check", table(("Assessment", "Count"), [
                (name.replace("_", " ").capitalize(), result) for name, result in progress["review"].items()
            ]) + f"<p>{escape(progress['review_notes'])}</p>"))
        if progress.get("release_decision"):
            sections.append(("Release decision", f"<p>{escape(progress['release_decision'])}</p>"))
    sections.append(("Current state", "<p><a href='index.html'>Open the CurrentState dashboard</a></p>"))
    with NamedTemporaryFile(dir=path.parent, prefix=".dirty-progress-", delete=False) as stream:
        staged = Path(stream.name)
    try:
        render(staged, "Dirty input trial · 30 minutes",
               "This page refreshes every 10 seconds during the session." if progress["status"] == "running"
               else "Ingestion and classification results from the bounded supplier-input session.", sections)
        if progress["status"] == "running":
            staged.write_text(staged.read_text().replace("<title>", "<meta http-equiv='refresh' content='10'><title>", 1))
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)


def select_articles(articles, entry, publish, limit, seed):
    first_by_group = {}
    for article in articles:
        product = article.product
        entry["articles"] += 1
        entry["identified"] += int(product.product_id is not None)
        entry["with_evidence"] += int(bool(product.evidence))
        if product.product_id and product.evidence and article.group not in first_by_group:
            first_by_group[article.group] = product
        if entry["articles"] % 500 == 0:
            entry["groups"] = len(first_by_group)
            publish()
    entry["groups"] = len(first_by_group)

    def rank(group):
        return hashlib.blake2b(f"{seed}/{group}".encode(), digest_size=16).digest()

    selected = sorted(first_by_group, key=rank)[:limit]
    entry["sample"] = len(selected)
    return [first_by_group[group] for group in selected]


def payload_id(payload):
    return "/".join(payload[f"Classification{level}Id"] for level in range(1, 5)) if payload else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", required=True)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--budget-seconds", default=1800, type=int)
    parser.add_argument("--sample-per-file", default=1100, type=int)
    parser.add_argument("--seed", default=18031, type=int)
    args = parser.parse_args()
    session = identifier(args.session)
    directory = ROOT / ".artifacts" / session
    directory.mkdir(exist_ok=True, parents=True)
    report_path = TASK / f"deliverables/CurrentState/session-{session}.html"
    progress_path = directory / "progress.json"
    baseline = read_json(BUNDLE / "manifest.json")
    write_json(directory / "execute-checksums.json", {
        "tools/dirty_trial.py": digest(Path(__file__)),
        "tools/dirty_adapters.py": digest(TASK / "tools/dirty_adapters.py"),
        "candidate_manifest": digest(BUNDLE / "manifest.json"),
    })
    paths = sorted(path for path in (TASK / "input/DirtyInputData").iterdir()
                   if path.is_file() and not path.name.startswith("."))
    progress = {
        "session_id": session, "status": "running", "phase": "Measuring released ingestion",
        "catalog_version": baseline["catalog"]["version"], "release_id": baseline["release_id"],
        "started_at": now(), "budget_seconds": args.budget_seconds, "seed": args.seed,
        "sample_per_file": args.sample_per_file,
        "files": {path.name: {"bytes": path.stat().st_size, "scanned_bytes": 0, "articles": 0,
                             "identified": 0, "groups": 0, "with_evidence": 0,
                             "semantic": {}, "lexical": {}, "invalid_paths": 0, "seconds": 0.0}
                  for path in paths},
    }
    start = monotonic()
    last_update = start - 10

    def publish(force=False):
        nonlocal last_update
        timestamp = monotonic()
        if force or timestamp - last_update >= 10:
            last_update = timestamp
            progress["updated_at"] = now()
            progress["elapsed_seconds"] = round(timestamp - start, 1)
            write_json(progress_path, progress)
            render_progress(report_path, progress)
            print(progress["phase"], f"{progress['elapsed_seconds']}s", flush=True)

    publish(True)
    try:
        for path in paths:
            with path.open("rb") as source:
                raw = source.read(MAX_FILE + 1)
            outcomes = Counter("identified" if product.product_id else product.reason or "unidentified"
                               for product in safe_parse(raw, path.name, path.suffix.lower()))
            entry = progress["files"][path.name]
            entry.update(baseline_outputs=sum(outcomes.values()), baseline_identified=outcomes["identified"],
                         baseline_outcomes=dict(outcomes))
        progress["phase"] = "Scanning supplier files"
        publish(True)
        samples = []
        for path in paths:
            entry = progress["files"][path.name]
            progress["phase"] = f"Scanning {path.name}"
            publish(True)

            def observed(position):
                entry["scanned_bytes"] = position
                publish()

            selected = select_articles(records(path, observed), entry, publish, args.sample_per_file, args.seed)
            samples.append(selected)
            publish(True)

        progress["phase"] = "Loading the pinned LFM3-1.7B model"
        publish(True)
        model = Classifier(BUNDLE, args.model_dir)
        model.warm()
        lexical = Classifier(BUNDLE, method="lexical-v2")
        lexical.search = model.search
        progress["device"] = model.model.device
        progress["phase"] = "Comparing lexical retrieval and LFM3 classification"
        publish(True)
        with (directory / "classified-records.jsonl").open("x", encoding="utf-8") as stream:
            for round_number, wave in enumerate(zip_longest(*samples), 1):
                for product in wave:
                    if product is None:
                        continue
                    if monotonic() - start >= args.budget_seconds - 15:
                        progress["phase"] = "Reached the time limit for inference"
                        progress["status"] = "sample_budget_exhausted"
                        publish(True)
                        return
                    begun = monotonic()
                    semantic_result, details = model.classify(product)
                    lexical_result, _ = lexical.classify(product)
                    sem, lex = (item["Classification"][0] for item in (semantic_result, lexical_result))
                    entry = progress["files"][product.source]
                    for key, result in (("semantic", sem), ("lexical", lex)):
                        status = result["Status"]
                        entry[key][status] = entry[key].get(status, 0) + 1
                    official = sem["EzBaseClassification"]
                    if official is not None:
                        path = payload_id(official)
                        if path not in model.catalog.nodes or official != model.catalog.result(path, official["DescriptionLanguage"]):
                            entry["invalid_paths"] += 1
                    entry["seconds"] += monotonic() - begun
                    stream.write(json.dumps({
                        "sample_order": round_number, "result": semantic_result, "evidence": product.evidence,
                        "lexical_leaf": payload_id(lex["EzBaseClassification"]), "lexical_status": lex["Status"],
                        "model_seconds": details["model_seconds"], "seconds": details["seconds"],
                    }, ensure_ascii=False) + "\n")
                    stream.flush()
                    publish()
        progress["phase"] = "Completed the selected sample"
        progress["status"] = "completed"
    except Exception as exception:
        progress["phase"] = f"Experiment failed with {type(exception).__name__}"
        progress["status"] = "failed"
        raise
    finally:
        publish(True)


if __name__ == "__main__":
    main()
