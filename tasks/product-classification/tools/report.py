"""Render the current task dashboard and a report for a completed session."""

import argparse
from html import escape
from pathlib import Path
import sys
from time import sleep

TASK = Path(__file__).resolve().parents[1]
ROOT = TASK.parents[1]
sys.path.insert(0, str(ROOT))
from framework.methodology.state import read_json
from framework.reporting.html import bullets, chart, render, table


OUTPUT = TASK / "deliverables/CurrentState"
EXPERIMENTS = TASK / "experiments"
NAMES = {
    "lexical": "Exact tokens", "fuzzy": "Character overlap", "lexical-v2": "Multilingual lexical",
    "semantic-fuzzy": "LFM3 reranker", "semantic-adapted": "LFM3 + LoRA",
    "semantic-hybrid": "LFM3 compact prompt", "semantic-fusion": "LFM3 score fusion",
    "lora": "LoRA training",
}


def metric(value):
    return f"{value['count']}/{value['n']} · {value['rate']:.1%}" if value["n"] else "—"


def paired_metric(arm, count, total):
    numerator, denominator = arm.get(count, 0), arm.get(total, 0)
    return f"{numerator:,}/{denominator:,} · {numerator / denominator:.1%}" if denominator else "—"


def evaluation_section(title, evaluations):
    values = []
    for evaluation in evaluations:
        metrics = evaluation["metrics"]
        values.append((
            NAMES[evaluation["method"]], metrics["cases"], metric(metrics["level4_exact_match"]),
            metric(metrics["coverage"]), metric(metrics["overall_correct"]),
            metric(metrics["appropriate_abstention"]),
        ))
    return title, table(("Method", "Cases", "L4 issued exact", "Coverage", "Overall correct", "Ambiguous abstentions"), values)


def report(session_id=None):
    state = read_json(TASK / "TASK_STATE.json")
    bundle = TASK / "deliverables/agenttrained"
    manifest = read_json(bundle / "manifest.json")
    catalog = read_json(bundle / "resources" / f"{manifest['catalog']['version']}.source.json")
    runs = sorted([read_json(path) for path in (EXPERIMENTS / "runs").glob("*.json")],
                  key=lambda run: run["started_at"])
    eval_dir = EXPERIMENTS / "evaluations"
    development = [read_json(eval_dir / f"{name}.json") for name in NAMES if (eval_dir / f"{name}.json").exists()]
    confirmation = [read_json(path) for path in sorted(eval_dir.glob("*-confirmation.json"))]
    active = [run for run in runs if run["status"] == "running"]
    metadata = state.get("session_summary", {})
    stable = state["stable_release"]
    stable_label = stable["release_id"] if stable else "No release promoted"
    layout = [
        ("Release", table(("Field", "Current value"), [
            ("Task definition", state["task_version"]), ("Teacher Framework", state["framework_version"]),
            ("Candidate", manifest["release_id"]), ("Stable", stable_label),
            ("Experimental bundles", ", ".join(state.get("experimental_candidates", {})) or "None"),
            ("Model", f"LFM3-1.7B · {manifest['models'][0]['revision'][:12]} · unadapted"),
            ("Catalog", f"{catalog['version']} · {catalog['validation']['nodes_by_depth']['4']:,} leaves · Dutch, German, English, French"),
            ("Execution", "Experiments running" if active else "No active experiments"),
        ])),
    ]
    recent_trial = next((item for item in reversed(state.get("sessions", [])) if item.get("evaluation")), None)
    if recent_trial is not None and session_id is None:
        trial = read_json(TASK / recent_trial["evaluation"])
        link = escape(Path(recent_trial["report"]).name, quote=True)
        rows = [
            (name, item["articles"], item["identified"], sum(item["semantic"].values()),
             item["semantic"].get("classified", 0), item["semantic"].get("needs_review", 0))
            for name, item in trial["files"].items()
        ]
        layout.insert(0, ("Latest supplier-input session",
                          f"<p><a href='{link}'>Open the 30-minute trial report</a></p>" +
                          table(("File", "Articles", "Identified", "Sample", "Classified", "Needs review"), rows)))
    if session_id is None:
        teacher_session = state.get("active_session") or next((
            item for item in reversed(state.get("sessions", [])) if item.get("mode") == "teacher_review"
        ), None)
        if teacher_session:
            link = escape(Path(teacher_session["report"]).name, quote=True)
            label = "Open live session progress" if state.get("active_session") else "Open the latest session report"
            layout.insert(0, ("Teacher session", f"<p><a href='{link}'>{label}</a></p>"))
            evaluation = teacher_session.get("teacher_evaluation", teacher_session.get("evaluation"))
            if evaluation and (TASK / evaluation).exists():
                paired = read_json(TASK / evaluation).get("confirmation_summary")
                if paired and paired["records"]:
                    arms = paired["metrics"]
                    layout.insert(1, ("Latest frozen synthetic confirmation", table(
                        ("Metric", "Reference", "Experimental candidate"), [
                            (name, paired_metric(arms["reference"], count, total),
                             paired_metric(arms["challenger"], count, total))
                            for name, count, total in (
                                ("Exact level-4 across eligible", "correct", "eligible"),
                                ("Coverage", "eligible_classified", "eligible"),
                                ("Exact level-4 among issued", "correct", "eligible_classified"),
                                ("Appropriate abstention", "appropriate_abstentions", "ambiguous"),
                            )
                        ]) + "<p>Supplier-shaped synthetic cases. Most are Dutch workwear.</p>"))
    if confirmation:
        deployed = next((value for value in confirmation if value["method"] == "semantic-fusion"), None)
        if deployed:
            metrics = deployed["metrics"]
            layout.append(("Candidate quality on synthetic confirmation", chart([
                (label, metrics[name]["rate"], f"n={metrics[name]['n']}")
                for name, label in (("level4_exact_match", "Issued exact match"), ("coverage", "Coverage"),
                                    ("overall_correct", "Overall correct"), ("appropriate_abstention", "Appropriate abstention"))
            ]) + "<p><small>Each denominator reflects the relevant subset. No real-product accuracy estimate is available.</small></p>"))
        layout.append(evaluation_section("Confirmation comparison", confirmation))
    if development:
        layout.append(evaluation_section("Development comparisons", development))
    if runs:
        layout.append(("Latest experiments", table(("Run", "State", "Time elapsed", "Outcome"), [
            (run["id"], run["status"], f"{run['elapsed_seconds']:.1f} s", run.get("conclusion", run["hypothesis"]))
            for run in runs if session_id is None or run["session_id"] == session_id
        ])))
    progress_files = sorted((EXPERIMENTS / "checkpoints").glob("*/progress.json"))
    if not progress_files:
        progress_files = sorted((EXPERIMENTS / "artifacts").glob("*/progress.json"))
    if progress_files:
        progress = read_json(progress_files[-1])
        steps = progress["history"]
        layout.append(("Training progress", table(("Measure", "Value"), [
            ("Completed updates", f"{len(steps)} / {progress['steps']}"),
            ("Trainable parameters", f"{progress['trainable_parameters']:,}"),
            ("Device", progress["device"]), ("Seed", progress["seed"]),
            ("First / final sampled loss", f"{steps[0]['loss']:.3f} / {steps[-1]['loss']:.3f}"),
            ("Training loop", f"{steps[-1]['elapsed_seconds']:.1f} s"),
            ("Candidate model", "The measured LoRA candidate regressed. Its checkpoint is available for experiments."),
        ])))
    if development or confirmation:
        layout.append(("Resource usage", table(("Benchmark", "Device", "Median", "P95", "Records/s", "Peak process RSS"), [
            (NAMES[value["method"]] + (" · confirmation" if value in confirmation else ""),
             resource["device"], f"{resource['median_latency_seconds']:.3f} s",
             f"{resource['p95_latency_seconds']:.3f} s", f"{resource['records_per_second']:.2f}",
             f"{resource['peak_process_rss_bytes'] / (1024 ** 3):.2f} GiB")
            for value in development + confirmation if (resource := value["resources"])
        ]) + "<p><small>RSS tracks process memory. Device allocations and electricity cost were not measured.</small></p>"))
    layout.append(("Known limitations", bullets(state["known_problems"] or ["No limitations have been recorded yet."])))
    layout.append(("Pending actions", bullets(state["next_steps"])))
    if session_id:
        start = EXPERIMENTS / "sessions" / f"{session_id}-start.json"
        initial = read_json(start) if start.exists() else {}
        previous = initial.get("state", {}).get("stable_release")
        session_runs = [run for run in runs if run["session_id"] == session_id]
        runtime = sum(run["elapsed_seconds"] for run in session_runs)
        sections = [
            ("Starting state", bullets(metadata.get("starting_state", []))),
            ("Inputs and source changes", bullets(metadata.get("changes", []))),
            ("Work completed", bullets(metadata.get("work", []))),
            ("Improvements and regressions", bullets(metadata.get("tradeoffs", []))),
            ("Failed experiments and validation retries", bullets(metadata.get("failures", []))),
            ("Session resources and release", table(("Measure", "Value"), [
                ("Recorded experiment time", f"{runtime:.1f} s of 10,800 s"),
                ("Environment", metadata.get("environment", "See machine-readable session metadata")),
                ("Prior stable release", previous["release_id"] if previous else "None"),
                ("Released", manifest["release_id"] + " · candidate"),
            ])),
            *layout,
        ]
        render(OUTPUT / f"session-{session_id}.html", f"Teacher session · {session_id}",
               "Recorded work, evaluation outcomes and release decision.", sections)
    else:
        session_links = []
        for item in state.get("sessions", []):
            path = Path(item["report"]).name
            session_links.append(f"<li><a href='{escape(path, quote=True)}'>{escape(item['id'])}</a></li>")
        if session_links:
            layout.append(("Session reports", "<ul>" + "".join(session_links) + "</ul>"))
        render(OUTPUT / "index.html", "Multilingual Product Classification",
               "Current release, experiment results and training status.", layout)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session")
    parser.add_argument("--watch", action="store_true", help="Refresh the dashboard every ten seconds")
    options = parser.parse_args()
    if options.session:
        report(options.session)
    report()
    if options.watch:
        while True:
            sleep(10)
            report()


if __name__ == "__main__":
    main()
