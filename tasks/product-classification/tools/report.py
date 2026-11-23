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
from dashboard import (benchmark, breadth_evidence, matched_native_evidence, render_index, reviewed_runs,
                       scroll_table, standalone_coverage_table, supplier_evidence, trained_model_comparison)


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


def dataset_manifest(state, name):
    location = state.get("datasets", {}).get(name)
    if location and (TASK / location).is_file():
        return read_json(TASK / location)
    return {}


def training_inventory(state):
    training = dataset_manifest(state, "training").get("records")
    roles_training = dataset_manifest(state, "training_roles_v2").get("records")
    breadth = dataset_manifest(state, "golden_synthetic_supplier_wide_development")
    development = dataset_manifest(state, "golden_synthetic_supplier_sample_development").get("records")
    confirmation = dataset_manifest(state, "golden_synthetic_supplier_sample_confirmation").get("records")
    sample_total = development + confirmation if development is not None and confirmation is not None else None
    split_detail = (f"{development:,} development · {confirmation:,} confirmation"
                    if sample_total is not None else "Supplier-shaped development and confirmation")
    rows = [("Bootstrap training data", training, "Registered weight-training dataset")]
    for key in sorted(state.get("datasets", {})):
        if key != "dirty_group_pools" and not key.startswith("dirty_group_pools_v"):
            continue
        pools = dataset_manifest(state, key)
        if not pools:
            continue
        version = pools["id"].rsplit("-", 1)[-1]
        rows.extend((
            (f"DirtyInput training pool {version}", pools["pools"]["training_pool"]["groups"], "Unreviewed source groups"),
            (f"DirtyInput evaluation holdout {version}", pools["pools"]["evaluation_holdout"]["groups"],
             "Frozen source groups awaiting verified labels"),
        ))
    if roles_training is not None:
        rows.append(("Product-role training data", roles_training, "Separate LoRA trial"))
    if authored := dataset_manifest(state, "training_catalog_natural_roles_v2"):
        rows.append(("Catalog and natural product-role training v2", authored["records"],
                     f"Training split · {authored['authored_records']} additional authored examples"))
    if curriculum := dataset_manifest(state, "article_role_curriculum"):
        rows.append(("Article-role adaptation curriculum", curriculum["records"],
                     f"Training split · {curriculum['groups']} groups after the overlap audit"))
    if shortlisted := dataset_manifest(state, "shortlisted_choice_training"):
        rows.append(("Shortlisted product choices", shortlisted["records"],
                     f"Training split · {shortlisted['groups']} groups after the overlap audit"))
    if reviewed := dataset_manifest(state, "reviewed_natural_choice_mix_v1"):
        rows.append(("Reviewed DirtyInput mixed choice training", reviewed["records"],
                     f"{reviewed['natural_records']:,} independently reviewed source groups · "
                     f"{reviewed['synthetic_records']:,} synthetic groups · training split"))
    if paired := dataset_manifest(state, "paired_assistant_choice_v1"):
        counts = paired["counts"]
        rows.append(("A/B/X product comparison training", paired["records"],
                     f"{counts['native']:,} reviewed DirtyInput groups · {counts['synthetic']:,} synthetic groups · "
                     f"{counts['review']:,} review targets · {paired['branches']} catalog branches"))
    if withheld := dataset_manifest(state, "paired_assistant_choice_withholding_v1"):
        rows.append(("Missing-category training contrasts", withheld["review_contrasts"],
                     f"Alternative supervision within the same {withheld['records']:,} registered product groups"))
    rows.append(("Golden Synthetic sample v3", sample_total, split_detail))
    if breadth:
        rows.append(("Golden Synthetic breadth panel", breadth["records"],
                     f"Development · {breadth['level1_branches']} catalog branches"))
    if natural := dataset_manifest(state, "golden_synthetic_natural_confirmation_v3"):
        rows.append(("Natural-language confirmation v3", natural["records"],
                     f"Frozen confirmation · {natural['eligible_groups']} catalog families · "
                     f"{natural['records'] - natural['eligible']} review cases"))
    for key, label, purpose in (
        ("catalog_breadth_training", "Catalog-derived training", "Training split"),
        ("catalog_breadth_development", "Catalog-derived development", "Development split"),
        ("catalog_breadth_confirmation", "Catalog-derived confirmation", "Frozen confirmation split"),
        ("golden_synthetic_natural_breadth_confirmation", "Natural-language confirmation", "Frozen confirmation split"),
        ("golden_synthetic_natural_breadth_confirmation_v2", "Natural-language confirmation v2", "Frozen confirmation split"),
        ("golden_synthetic_machine_power_development", "Machine power contrasts", "Development split"),
        ("golden_synthetic_machine_power_confirmation", "Machine power confirmation", "Frozen confirmation split"),
        ("article_series_training", "Article and series evidence", "Training split"),
        ("article_series_development", "Article and series evidence", "Development split"),
        ("article_series_confirmation", "Article and series evidence", "Frozen confirmation split"),
        ("article_role_v2_training", "Article and adjacent roles", "Training split"),
        ("article_role_v2_development", "Article and adjacent roles", "Development split"),
        ("article_role_v2_confirmation", "Article and adjacent roles", "Frozen confirmation split"),
        ("xml_provenance_development", "Numbered WebshopXML evidence", "Golden Synthetic development split"),
        ("xml_provenance_confirmation", "Numbered WebshopXML evidence", "Golden Synthetic frozen confirmation split"),
        ("natural_product_evidence_development", "Natural product evidence v1", "Golden Synthetic development split"),
        ("natural_product_evidence_confirmation", "Natural product evidence v1", "Golden Synthetic frozen confirmation split"),
        ("natural_product_evidence_v2_development", "Natural product evidence v2", "Golden Synthetic development split"),
        ("natural_product_evidence_v2_confirmation", "Natural product evidence v2", "Golden Synthetic frozen confirmation split"),
        ("source-shaped-scale-v2-train", "Source-shaped scale v2", "Training split"),
        ("source-shaped-scale-v2-development", "Source-shaped scale v2", "Golden Synthetic development split"),
        ("source-shaped-scale-v2-confirmation", "Source-shaped scale v2", "Golden Synthetic frozen confirmation split"),
        ("source-scale-entailment-v2-audited", "Audited candidate support articles", "Training split"),
        ("source-scale-matched-entailment-v3", "Matched support and rejection articles", "Training split"),
        ("explicit-catalog-scope-query-v1-train", "Catalog scope query articles", "Training split"),
        ("source-evidence-boundaries-v1-development", "Delivered-item evidence", "Golden Synthetic development split"),
        ("source-evidence-boundaries-v1-confirmation", "Delivered-item evidence", "Golden Synthetic frozen confirmation split"),
        ("independent_dirtyinput_v2_development", "Independent product evidence v2", "Golden Synthetic development split"),
        ("independent_dirtyinput_v2_confirmation", "Independent product evidence v2", "Golden Synthetic frozen confirmation split"),
    ):
        added = dataset_manifest(state, key)
        if added:
            unit = (f"{added['families']} catalog families" if "families" in added
                    else f"{added['groups']} product groups")
            rows.append((label, added["records"], f"{purpose} · {unit}"))
    return scroll_table(("Dataset", "Examples", "Purpose"), [
        (label, f"{count:,}" if count is not None else "Unrecorded", detail) for label, count, detail in rows
    ])


def report(session_id=None):
    state = read_json(TASK / "TASK_STATE.json")
    eval_dir = EXPERIMENTS / "evaluations"
    session_evaluation = eval_dir / f"{session_id}.json" if session_id else None
    archive = read_json(session_evaluation) if session_evaluation and session_evaluation.is_file() else {}
    if archive.get("mode") == "teacher_review":
        from long_trial import page

        destination = OUTPUT / f"session-{session_id}.html"
        active_session = state.get("active_session") or {}
        if active_session.get("id") != session_id or not destination.is_file():
            page(destination, archive)
        return
    bundle = TASK / "deliverables/agenttrained"
    manifest = read_json(bundle / "manifest.json")
    catalog = read_json(bundle / "resources" / f"{manifest['catalog']['version']}.source.json")
    runs = sorted([read_json(path) for path in (EXPERIMENTS / "runs").glob("*.json")],
                  key=lambda run: run["started_at"])
    development = [read_json(eval_dir / f"{name}.json") for name in NAMES if (eval_dir / f"{name}.json").exists()]
    confirmation = [read_json(path) for path in sorted(eval_dir.glob("*-confirmation.json"))]
    active = [run for run in runs if run["status"] == "running"]
    active_session = state.get("active_session")
    execution = ("Teacher session active · see live progress" if active_session
                 else "Experiments running" if active else "No active experiments")
    metadata = state.get("session_summary", {})
    stable = state["stable_release"]
    stable_label = stable["release_id"] if stable else "No release promoted"
    layout = [
        ("Release", table(("Field", "Current value"), [
            ("Task definition", state["task_version"]), ("Teacher Framework", state["framework_version"]),
            ("Workspace CLI package", manifest["release_id"]), ("Stable", stable_label),
            ("Recommended experimental package", state.get("recommended_experimental_candidate") or "None"),
            ("Verified experimental machine candidate", state.get("latest_machine_candidate", "None")),
            ("Verified experimental title and machine candidate", state.get("latest_title_candidate", "None")),
            ("Verified experimental standard candidate", state.get("latest_standard_candidate", "None")),
            ("Verified experimental article-context candidate", state.get("latest_article_context_candidate", "None")),
            ("Experimental bundles", ", ".join(state.get("experimental_candidates", {})) or "None"),
            ("Model", f"LFM3-1.7B · {manifest['models'][0]['revision'][:12]} · unadapted"),
            ("Catalog", f"{catalog['version']} · {catalog['validation']['nodes_by_depth']['4']:,} leaves · Dutch, German, English, French"),
            ("Execution", execution),
        ])),
    ]
    if session_id is None:
        sessions = list(reversed(state.get("sessions", [])))
        if active_session:
            sessions.insert(0, active_session)
        archives = [(session, session_archive(session)) for session in sessions]
        trial_session, trial = next(((session, archive) for session, archive in archives
                                     if archive.get("files") and archive.get("input_unchanged_during_trial")), ({}, {}))
        recommended = state.get("recommended_experimental_candidate")
        headline = f"Experimental package · {recommended}" if recommended else "Experimental package evaluation"
        live = None
        overview = []
        position_balanced = state.get("latest_position_balanced_native_comparison")
        if position_balanced:
            latest = read_json(TASK / position_balanced)
            headline = "Matched evaluation on actual DirtyInput"
            overview.append(("position-balanced-native", "Current classification quality", matched_native_evidence(latest)))
        if learned := state.get("latest_learned_review_native_comparison"):
            overview.append(("learned-review-native", "Trained comparator on the same DirtyInput sample",
                             matched_native_evidence(read_json(TASK / learned))))
        receipt = metadata.get("matched_native_comparison")
        if receipt:
            comparison = read_json(TASK / receipt)
            headline = "Matched evaluation on actual DirtyInput"
            previous = matched_native_evidence(comparison)
            if position_balanced:
                layout.append(("Earlier matched DirtyInput comparison", previous))
            else:
                overview.append(("matched-native", "Current classification quality", previous))
            seen = {receipt}
            while (earlier := comparison.get("previous_comparison")) and earlier not in seen:
                seen.add(earlier)
                historic = read_json(TASK / earlier)
                heading = "<p>Earlier comparison on its own matched DirtyInput panels.</p>"
                layout.append(("Earlier matched DirtyInput comparison", heading + matched_native_evidence(historic)))
                comparison = historic
        if retraining := state.get("latest_retraining_native_comparison"):
            overview.append(("retraining-native", "Retraining on the same DirtyInput benchmark",
                             trained_model_comparison(read_json(TASK / retraining))))
        if scale_trial := state.get("latest_scale_native_comparison"):
            comparison = read_json(TASK / scale_trial)
            bars = []
            for key, measure in comparison["totals"].items():
                label = "Recommended LFM3" if key == "reference" else key
                exact, eligible = measure["exact"], measure["eligible"]
                if eligible:
                    bars.append((label, exact / eligible, f"{exact}/{eligible}"))
            overview.append(("scale-native", "New blinded DirtyInput groups",
                             chart(bars) + trained_model_comparison(comparison)))
        if targeted := metadata.get("targeted_native_comparison"):
            comparison = read_json(TASK / targeted)
            scope = "<p class='scope'>This separate sample concentrates on recent Makita legacy cases.</p>"
            overview.append(("targeted-native", "Targeted legacy evaluation", scope + matched_native_evidence(comparison)))
        for location in metadata.get("native_scope_extensions", []):
            comparison = read_json(TASK / location)
            overview.append((Path(location).stem, comparison["title"], matched_native_evidence(comparison)))
        latest_teacher = active_session or next((session for session in sessions
                                                 if session.get("mode") == "teacher_review"), None)
        if latest_teacher:
            label = "Open live session progress" if active_session else "Open the latest session report"
            live = Path(latest_teacher["report"]).name, label
        common_benchmarks = {}
        for _, archive in reversed(archives):
            for release, entry in archive.get("common_cohort_benchmarks", {}).items():
                if entry.get("status") == "complete" or common_benchmarks.get(release, {}).get("status") != "complete":
                    common_benchmarks[release] = entry
        for session, archive in archives:
            if archive.get("confirmation_summary", {}).get("records"):
                frozen = benchmark(state, session, archive, common_benchmarks)
                if receipt:
                    scope = "<p>This benchmark records regression results on the earlier supplier-shaped synthetic dataset.</p>"
                    layout.append(("Historical frozen Golden Synthetic benchmark", scope + frozen))
                else:
                    overview.append(("hero", "Exact match against the frozen Golden Synthetic benchmark", frozen))
                break
        evidence = supplier_evidence(trial, archives, recommended, state.get("input_fingerprints"),
                                     collapse_reviews=bool(receipt))
        overview.append(("supplier", "Evaluation on actual DirtyInput", evidence))
        latest_breadth = next((item for item in reviewed_runs(archives) if item.get("panels")), None)
        if latest_breadth:
            overview.append(("breadth", "Exploratory classification breadth", breadth_evidence(latest_breadth)))
        inventory = training_inventory(state)
        if trial:
            link = escape(Path(trial_session["report"]).name, quote=True)
            rows = [
                (name, item["articles"], item["identified"], sum(item["semantic"].values()),
                 item["semantic"].get("classified", 0), item["semantic"].get("needs_review", 0))
                for name, item in trial["files"].items()
            ]
            inventory += ("<details style='margin-top:1rem'><summary>Recorded supplier-input trial</summary>"
                          f"<p><a href='{link}'>Open the supplier-input trial report</a></p>"
                          + scroll_table(("File", "Articles", "Identified", "Sample", "Classified", "Needs review"), rows)
                          + "</details>")
        layout.insert(0, ("Data and training inventory", inventory))
    if confirmation:
        deployed = next((value for value in confirmation if value["method"] == "semantic-fusion"), None)
        if deployed:
            metrics = deployed["metrics"]
            layout.append(("Early candidate quality on synthetic confirmation", chart([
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
    recent_training = state.get("latest_training", {})
    latest_progress = TASK / recent_training["progress"] if recent_training.get("progress") else None
    if latest_progress is None:
        historical = sorted((EXPERIMENTS / "checkpoints").glob("*/progress.json"))
        historical = historical or sorted((EXPERIMENTS / "artifacts").glob("*/progress.json"))
        latest_progress = historical[-1] if historical else None
    if latest_progress and latest_progress.is_file():
        progress = read_json(latest_progress)
        steps = progress["history"]
        selection = recent_training.get("outcome", "Quality comparison pending" if recent_training else
                                       "The bootstrap adapter regressed in its comparison")
        layout.append(("Latest recorded weight training", table(("Measure", "Value"), [
            ("Completed updates", f"{len(steps)} / {progress['steps']}"),
            ("Trainable parameters", f"{progress['trainable_parameters']:,}"),
            ("Device", progress["device"]), ("Seed", progress["seed"]),
            ("First / final sampled loss", f"{steps[0]['loss']:.3f} / {steps[-1]['loss']:.3f}"),
            ("Training loop", f"{steps[-1]['elapsed_seconds']:.1f} s"),
            ("Evaluation", selection),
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
        budget = archive.get("budget_seconds", 10800)
        coverage = standalone_coverage_table(reversed(archive.get("rounds", [])), initial.get("input_fingerprints", {}))
        sections = [
            ("Starting state", bullets(metadata.get("starting_state", []))),
            ("Inputs and source changes", bullets(metadata.get("changes", []))),
            ("Work completed", bullets(metadata.get("work", []))),
            ("Improvements and regressions", bullets(metadata.get("tradeoffs", []))),
            ("Failed experiments and validation retries", bullets(metadata.get("failures", []))),
            ("Session resources and release", table(("Measure", "Value"), [
                ("Recorded experiment time", f"{runtime:.1f} s of {budget:,} s"),
                ("Environment", metadata.get("environment", "See machine-readable session metadata")),
                ("Prior stable release", previous["release_id"] if previous else "None"),
                ("Released", manifest["release_id"] + " · candidate"),
            ])),
            *layout,
        ]
        if coverage:
            sections.insert(0, ("Standalone DirtyInput outcome coverage", coverage))
        render(OUTPUT / f"session-{session_id}.html", f"Teacher session · {session_id}",
               "Recorded work, evaluation outcomes and release decision.", sections)
    else:
        session_links = []
        for item in state.get("sessions", []):
            path = Path(item["report"]).name
            session_links.append(f"<li><a href='{escape(path, quote=True)}'>{escape(item['id'])}</a></li>")
        if session_links:
            layout.append(("Session reports", "<ul>" + "".join(session_links) + "</ul>"))
        render_index(OUTPUT / "index.html", overview, layout, headline, live)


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
