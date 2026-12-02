"""Write the session report and status dashboard from reviewed GS1 receipts."""

import argparse
from collections import Counter
from pathlib import Path
from html import escape
import json
import sys

from catalog import TASK

sys.path.insert(0, str(TASK.parents[1]))
from framework.reporting.html import bullets, chart, render, table

SESSION = "gs1-hour-20261202"
ARTIFACTS = TASK / "assets/sessions" / SESSION
CURRENT = TASK / "deliverables/CurrentState"


def read(path):
    return json.loads(path.read_text())


def counts(record, metric):
    if not record:
        return "—"
    return f"{record[metric]}/{record['n']}" if metric in record else "—"


def speed(first, second):
    if not first or not second or not first.get("seconds") or not second.get("seconds"):
        return "—"
    return round(60 * second["n"] / (first["seconds"] + second["seconds"]), 1)


def display_name(value):
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        return value.encode("utf-8", "surrogateescape").decode("cp1252", "replace")
    return value


def run_summary(receipts, session=SESSION):
    rows = []
    for path, note in receipts:
        baseline, challenger = note.get("baseline", {}), note.get("challenger", {})
        reference = note.get("incumbent", baseline)
        if isinstance(reference, int):
            reference = {"correct": reference, "n": note["n"]}
        if isinstance(challenger, int):
            challenger = {"correct": challenger, "n": note["n"]}
        if "full_recall" in challenger:
            a = f"{reference['full_recall'].get('1', 0)}/{reference['n']} exact"
            b = f"{challenger['full_recall'].get('1', 0)}/{challenger['n']} exact"
            depth = f"{reference['full_recall'].get('20', 0)} → {challenger['full_recall'].get('20', 0)}"
        else:
            a, b, depth = counts(reference, "correct"), counts(challenger, "correct"), "—"
        rows.append((path.stem.removeprefix(session + "-"), note.get("status", "reviewed"),
                     a, b, depth, speed(reference, challenger), note.get("decision", "")))
    return table(("Run", "Status", "Comparator", "Challenger", "Top-20 hits", "Paired cases/min", "Teacher decision"), rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--wall-minutes", type=float, required=True)
    args = parser.parse_args()
    state = read(TASK / "TASK_STATE.json")
    receipts = [(p, read(p)) for p in sorted((TASK / "experiments/runs").glob(f"{SESSION}-*.json"))]
    profile = read(args.profile)
    languages = Counter()
    for row in profile:
        languages.update(row["languages"])
    profile_rows = [(display_name(item["source"]), item["scope"],
                     item["identified"], item["groups"], item.get("gtin_valid", "—"),
                     ", ".join(key or "unknown/mixed" for key in item["languages"]) or "—",
                     sum(item.get("record_errors", {}).values()))
                    for item in profile]
    dataset_rows = [(key, item["groups"], item.get("bricks", "—"),
                     item.get("families", "—"), item.get("scope", ""))
                    for key, item in state["datasets"].items() if "groups" in item]
    total_identified = sum(item["identified"] for item in profile)
    total_groups = sum(item["groups"] for item in profile)
    synthetic = next(note for path, note in receipts if path.stem.endswith("-06-retrieval-confirmation"))
    protected = next(note for path, note in receipts if path.stem.endswith("-19-native-retrieval-confirmation"))
    attr = next(note for path, note in receipts if path.stem.endswith("-08-attribute-confirmation"))
    qty = next(note for path, note in receipts if path.stem.endswith("-16-quantities-confirmation"))
    measures = [
        ("Native top-20 before native training", protected["incumbent"]["full_recall"]["20"]
         / protected["incumbent"]["n"], protected["incumbent"]["n"]),
        ("Native top-20 after native training", protected["challenger"]["full_recall"]["20"]
         / protected["challenger"]["n"], protected["challenger"]["n"]),
        ("Native exact brick after native training", protected["challenger"]["full_recall"]["1"]
         / protected["challenger"]["n"], protected["challenger"]["n"]),
        ("Synthetic conditional attribute exact", attr["challenger"]["correct"]
         / attr["challenger"]["n"], attr["challenger"]["n"]),
        ("Synthetic quantity exact", qty["challenger"]["correct"]
         / qty["challenger"]["n"], qty["challenger"]["n"]),
    ]
    if pipeline := state.get("pipeline_evaluation"):
        measures.append(("File-to-result synthetic brick exact", pipeline["brick_correct"]
                         / pipeline["eligible_bricks"], pipeline["eligible_bricks"]))
    report_sections = [
        ("Starting state and compute", bullets([
            "The task started without a classifier, labeled dataset, trained weights, or release.",
            f"Task {state['task_version']} and framework {state['framework_version']}. "
            f"Session budget 60 minutes. Elapsed working window about {args.wall_minutes:.0f} minutes.",
            "NVIDIA GeForce RTX 5090 (32 GiB), 120 reported CPU threads, and Python 3.12 with CUDA Torch.",
            "LFM3-1.7B was read from a task-owned copy of the permitted and pinned base snapshot.",
        ])),
        ("Ingestion and evidence", table(("Source", "Scan scope", "Articles with IDs", "Source groups", "Valid GTINs",
                                         "Languages", "Record errors"), profile_rows) + bullets([
            f"{total_identified:,} identifiable article records across the measured source files.",
            f"{total_groups:,} source-local groups. Shared articles and translations can occur across source files.",
            "The Festo PDF contains series links and text but has no verified article-level extraction.",
        ])),
        ("Evaluation coverage", table(("Panel", "Groups", "Bricks", "Families", "Scope"), dataset_rows)),
        ("Selected measurements", chart(measures) + bullets([
            f"First frozen synthetic panel exact full-catalog top-1 was "
            f"{synthetic['baseline']['full_recall']['1']} → {synthetic['challenger']['full_recall']['1']} out of "
            f"{synthetic['challenger']['n']}.",
            f"Conditional attribute fills were correct in {attr['challenger']['supported']} of "
            f"{attr['challenger']['emitted']} emitted decisions and covered {attr['challenger']['supported']} of "
            f"{attr['challenger']['expected']} eligible values.",
            f"Quantity fills were correct in {qty['challenger']['supported']} of "
            f"{qty['challenger']['emitted']} emitted decisions.",
        ] + state.get("pipeline_summary", []))),
        ("Experiments and review decisions", run_summary(receipts)),
        ("Representative remaining errors", bullets(state["known_problems"])),
        ("Next experiments", bullets(state["next_steps"])),
    ]
    report = CURRENT / f"{SESSION}.html"
    render(report, "GS1 Teacher session, 2 December 2026",
           "Semantic GPC classification, learned extraction and deterministic supplier ingestion", report_sections)
    render(CURRENT / "index.html", "GS1 classification current state",
           "Experimental. Model checkpoint, validation evidence and current limitations.",
           [("Current checkpoint", bullets([
                f"Task version {state['task_version']} and framework {state['framework_version']}.",
                f"Candidate {state.get('candidate') or 'unselected'}. Stable release pending.",
                "LiquidAI LFM3-1.7B with task-owned LoRA adapters.",
            ]) + f"<p><a href='{escape(report.name)}'>Full session report</a></p>"),
            ("Measurements", chart(measures)),
            ("Open issues", bullets(state["known_problems"])),
            ("Next experiments", bullets(state["next_steps"]))])


if __name__ == "__main__":
    main()
