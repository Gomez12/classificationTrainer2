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


def session_archive(session):
    location = session.get("teacher_evaluation") or session.get("evaluation")
    if location and (TASK / location).is_file():
        return read_json(TASK / location)
    return {}


def count_chart(rows, total):
    if not total:
        return ""
    measures = []
    for label, value in rows:
        measures.append(
            f"<span style='overflow-wrap:anywhere'>{escape(label)}</span>"
            f"<span style='text-align:right;white-space:nowrap'>{value:,} / {total:,}</span>"
            f"<meter min='0' max='{total}' value='{value}' aria-label='{escape(label, quote=True)}' "
            "style='grid-column:1 / -1;margin-bottom:.25rem'></meter>"
        )
    return ("<div style='display:grid;grid-template-columns:minmax(0,1fr) auto;"
            "gap:.25rem .6rem;align-items:center;font-variant-numeric:tabular-nums'>"
            + "".join(measures) + "</div>")


def dataset_manifest(state, name):
    location = state.get("datasets", {}).get(name)
    if location and (TASK / location).is_file():
        return read_json(TASK / location)
    return {}


def data_volumes(state, trial):
    files = trial.get("files", {})
    dirty_articles = sum(item["articles"] for item in files.values()) if files else None
    training = dataset_manifest(state, "training").get("records")
    development = dataset_manifest(state, "golden_synthetic_supplier_sample_development").get("records")
    confirmation = dataset_manifest(state, "golden_synthetic_supplier_sample_confirmation").get("records")
    sample_total = development + confirmation if development is not None and confirmation is not None else None
    split_detail = (f"{development:,} development · {confirmation:,} confirmation"
                    if sample_total is not None else "Supplier-shaped development and confirmation")
    volumes = [
        ("DirtyInput articles", dirty_articles, "Articles counted across the recorded supplier exports"),
        ("Training data", training, "Examples in the registered weight-training dataset"),
        ("Golden Synthetic sample v3", sample_total, split_detail),
    ]
    cards = []
    for label, count, detail in volumes:
        number = f"{count:,}" if count is not None else "Unrecorded"
        cards.append(
            "<div style='flex:1 1 12rem;padding:1rem;border:1px solid var(--line);border-radius:8px'>"
            f"<dt>{escape(label)}</dt><dd style='margin:0;font-size:1.55rem;font-weight:650'>{number}</dd>"
            f"<dd style='margin:0'><small>{escape(detail)}</small></dd></div>"
        )
    inventory = count_chart([(name, item["articles"]) for name, item in files.items()], dirty_articles)
    return ("<dl style='display:flex;flex-wrap:wrap;gap:.75rem;margin:0 0 1rem'>"
            + "".join(cards) + "</dl>" + inventory)


def confirmation_view(state, session, archive):
    summary = archive["confirmation_summary"]
    arms = summary["metrics"]
    reference, candidate = arms["reference"], arms["challenger"]
    eligible = candidate.get("eligible", 0)
    ambiguous = candidate.get("ambiguous", 0)
    cohort = (f"<p><strong>{summary['records']:,} / {summary['target']:,} scored records.</strong> "
              f"{eligible:,} with a Teacher-assigned label and {ambiguous:,} intentionally unclear.</p>")
    pending = state.get("pending_confirmation", {})
    reference_label, candidate_label = "Reference runtime", "AgentTrained candidate"
    if pending.get("confirmation_session") == session["id"] and pending.get("dataset"):
        if bundle := pending.get("reference_bundle"):
            reference_label = f"Reference · {bundle}"
        if bundle := pending.get("bundle"):
            candidate_label = f"AgentTrained · {bundle}"
        manifest = (TASK / pending["dataset"]).with_suffix(".manifest.json")
        if manifest.is_file() and (unresolved := read_json(manifest).get("unresolved")) is not None:
            cohort += (f"<p><small>{unresolved:,} unresolved reference records excluded from scoring. "
                       "The supplier sample is primarily Dutch workwear.</small></p>")
    progress = count_chart([
        ("Teacher assigned a level-4 reference", eligible),
        ("AgentTrained classified reference-labeled cases", candidate.get("eligible_classified", 0)),
        ("AgentTrained matched the Teacher at level 4", candidate.get("correct", 0)),
    ], eligible)
    total = (f"<p><small>Across all {summary['records']:,} scored cases, AgentTrained issued "
             f"{candidate.get('classified', 0):,} labels. The chart follows the {eligible:,} cases "
             "with a Teacher-assigned reference.</small></p>")
    measures = table(("Metric", reference_label, candidate_label), [
        (label, paired_metric(reference, count, population), paired_metric(candidate, count, population))
        for label, count, population in (
            ("Correct across reference-labeled cases", "correct", "eligible"),
            ("Coverage on reference-labeled cases", "eligible_classified", "eligible"),
            ("Correct among issued on reference-labeled cases", "correct", "eligible_classified"),
            ("Appropriate abstention on intentionally unclear cases", "appropriate_abstentions", "ambiguous"),
        )
    ])
    link = escape(Path(session["report"]).name, quote=True)
    return cohort + progress + total + measures + f"<p><a href='{link}'>Open this confirmation report</a></p>"


def supplier_audit_view(archive):
    for run in reversed(archive.get("rounds", [])):
        audit = run.get("metrics", {}).get("challenger", {}).get("audit", {})
        if run.get("audit") == "holdout" and run.get("teacher_review") and audit.get("cases"):
            cases = audit["cases"]
            bars = count_chart([
                ("Teacher reviewed a supplier product", cases),
                ("AgentTrained issued a classification", audit.get("classified", 0)),
                ("AgentTrained matched the reviewed product type", audit.get("compatible", 0)),
            ], cases)
            return (f"<p><strong>Real supplier audit · run {run['round']}.</strong> "
                    "The audit checks broad product type. Exact supplier accuracy is still unverified.</p>" + bars)
    return ""


def native_teacher_view(archive):
    for run in reversed(archive.get("rounds", [])):
        review = run.get("native_review")
        if not review or not run.get("teacher_review"):
            continue
        before, after = (run["metrics"][arm]["native_teacher"] for arm in ("reference", "challenger"))
        labeled = after["labeled"]
        eligible = labeled.get("eligible", 0)
        source = escape(review["source"])
        bars = count_chart([
            ("Teacher assigned a provisional level-4 reference", eligible),
            ("AgentTrained classified a reference-labeled article", labeled.get("eligible_classified", 0)),
            ("AgentTrained matched the Teacher at level 4", labeled.get("correct", 0)),
        ], eligible)
        return (
            f"<p><strong>{source} · {after['cases']:,} of {review['records']:,} articles processed.</strong> "
            f"AgentTrained issued {after.get('classified', 0):,} labels overall. "
            f"{review['records'] - review['eligible']:,} unresolved references are outside exact scoring.</p>"
            + bars + table(("Metric", "Reference", "Candidate"), [
                ("Exact / provisionally labeled", paired_metric(before["labeled"], "correct", "eligible"),
                 paired_metric(labeled, "correct", "eligible")),
                ("Classified / processed", paired_metric(before, "classified", "cases"),
                 paired_metric(after, "classified", "cases")),
            ])
            + "<p><small>These are provisional Teacher judgments from one supplier file. "
              "Independent real-world accuracy remains unverified.</small></p>"
        )
    return ""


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
    if session_id is None:
        sessions = list(reversed(state.get("sessions", [])))
        active_session = state.get("active_session")
        if active_session:
            sessions.insert(0, active_session)
        archives = [(session, session_archive(session)) for session in sessions]
        trial_session, trial = next(((session, archive) for session, archive in archives
                                     if archive.get("files") and archive.get("input_unchanged_during_trial")), ({}, {}))
        overview = []
        latest_teacher = active_session or next((session for session in sessions
                                                 if session.get("mode") == "teacher_review"), None)
        if latest_teacher:
            link = escape(Path(latest_teacher["report"]).name, quote=True)
            label = "Open live session progress" if state.get("active_session") else "Open the latest session report"
            overview.append(("Teacher session", f"<p><a href='{link}'>{label}</a></p>"))
        inventory = data_volumes(state, trial)
        if trial:
            link = escape(Path(trial_session["report"]).name, quote=True)
            rows = [
                (name, item["articles"], item["identified"], sum(item["semantic"].values()),
                 item["semantic"].get("classified", 0), item["semantic"].get("needs_review", 0))
                for name, item in trial["files"].items()
            ]
            inventory += ("<details style='margin-top:1rem'><summary>Recorded supplier-input trial</summary>"
                          f"<p><a href='{link}'>Open the supplier-input trial report</a></p>"
                          + table(("File", "Articles", "Identified", "Sample", "Classified", "Needs review"), rows)
                          + "</details>")
        overview.append(("Input and dataset volumes", inventory))
        for session, archive in archives:
            if archive.get("confirmation_summary", {}).get("records"):
                overview.append(("Teacher and AgentTrained · frozen synthetic confirmation",
                                 confirmation_view(state, session, archive)))
                if audit := supplier_audit_view(archive):
                    overview.append(("Teacher and AgentTrained · supplier product types", audit))
                break
        for _, archive in archives:
            if native := native_teacher_view(archive):
                overview.append(("Teacher and AgentTrained · native maintenance review", native))
                break
        layout[0:0] = overview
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
        layout.append(("Latest recorded weight training", table(("Measure", "Value"), [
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
