"""Operate one reviewed experiment at a time for the EZ-base classification task."""

from datetime import datetime, timedelta, timezone
import gzip
from itertools import islice
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

from framework.experiments.runner import now, run
from framework.methodology.state import ROOT, digest, git, identifier, inventory as file_inventory, prepare, read_json, write_json
from framework.release_management.releases import verify
from framework.reporting.html import bullets, chart, render, table
from progress_dashboard import render_progress_dashboard
from teacher_dashboard import TERMINAL

TASK = ROOT / "tasks/ezbaseclassification"
REPORTS = TASK / "deliverables/Reports"
STATE = TASK / "TASK_STATE.json"
INDEX = ROOT / "PROJECT_INDEX.json"
SESSION = identifier(os.environ.get("EZBASE_TEACHER_SESSION", "teacher-30m-20261123"))
FOLDER = ROOT / ".artifacts/ezbaseclassification" / SESSION
ARCHIVE = TASK / f"experiments/evaluations/{SESSION}.json"
INPUT = TASK / "input/DirtyInputData"
SOURCE_TASK = ROOT / "tasks/product-classification"
RELEASE = ROOT / ".artifacts/releases/product-classification/v0.4.49-position-balanced-rc.2"
RELEASE_HASH = "685d8947e3f02c059f61c7483afcbdcf949606933cefbf2ec05b27ae3e58880e"
CATALOG = TASK / "references/catalogs/ezbase-2c326a7942e50dfe69df.json.gz"
PROFILE_RECEIPT = SOURCE_TASK / "experiments/sessions/teacher-eight-hour-20261123-start.json"
PROGRESS = FOLDER / "progress.json"
CATALOG_INDEX = FOLDER.parent / "lancedb-catalogs"


def render_session(progress, *, dashboard_only=False):
    state = read_json(STATE)
    session = identifier(progress["session"])
    report = REPORTS / f"session-{session}.html"
    if not dashboard_only:
        render_session_report(progress, state, report)
    try:
        render_progress_dashboard(TASK, state, progress, TASK / "deliverables/CurrentState/index.html")
    except (KeyError, OSError, ValueError) as error:
        if dashboard_only:
            raise
        print(f"Progress dashboard could not be rendered: {error}", file=sys.stderr)


def render_session_report(progress, state, report):
    phases = progress["runs"] + ([progress["current"]] if progress.get("current") else [])
    cadence = "Manual review between runs of up to fifteen minutes"
    if progress.get("single_run"):
        cadence = "One bounded run with fifteen-minute progress reviews"
    elif limit := progress.get("run_limit_seconds"):
        cadence = f"Manual review between runs of up to {limit / 60:g} minutes, with fifteen-minute progress reviews"
    sections = [("Session", table(("Measure", "Value"), [
        ("Status", progress["status"]), ("Current activity", progress["phase"]),
        ("Task definition", state["task_version"]), ("Framework", state["framework_version"]),
        ("Model", progress["model"]["id"]), ("Scheduled end (UTC)", progress["deadline"]),
        ("Authorized experimental budget", f"{progress['budget_seconds'] / 60:g} minutes"),
        *([("Elapsed session time", f"{progress['wall_seconds'] / 60:.1f} minutes")] if "wall_seconds" in progress else []),
        *([("Bounded experiment runtime", f"{progress['experimental_seconds'] / 60:.1f} minutes")]
          if "experimental_seconds" in progress else []),
        *([("Accelerator", accelerator)] if (accelerator := progress.get("environment", {}).get("accelerator")) else []),
        ("Cadence", cadence),
        ("Stable release", state["stable_release"] or "Pending"),
    ])), ("DirtyInput inventory", table(("Archive", "Articles", "Source groups", "Format", "Declared language",
                                        "Fresh identifiers"), [
        (name, f"{row['articles']:,}", f"{row['groups']:,}", row["format"], row["declared_language"],
         f"{row['identified_sample']}/{row['ingestion_sample']}")
        for name, row in progress["source_profile"].items()
    ]) + "<p>Full counts come from fingerprint-matched previous parsing. Fresh samples verify each file can be read.</p>")]
    if extra := progress.get("additional_input_profiles"):
        sections.append(("Additional input inventory", table(
            ("Input", "Articles", "Source groups", "Format", "Declared language", "Ingestion failures"),
            [(name, item["articles"], item["groups"], item["format"], item["declared_language"],
              sum(item["failures"].values())) for name, item in extra.items()],
        )))
    if phases:
        sections.append(("Runs", table(("Run", "Hypothesis", "Status", "Seconds", "Teacher decision"), [
            (entry["id"], entry["hypothesis"], entry["status"], entry.get("elapsed_seconds", "—"),
             entry.get("review", {}).get("decision", "Awaiting Teacher review")) for entry in phases
        ])))
    builds = [entry["dataset"] for entry in phases if "dataset" in entry]
    if builds:
        data = builds[-1]
        sections.append(("Generated training dataset", table(("Measure", "Value"), [
            ("Synthetic records", f"{data['records']:,}"), ("Initial article-based target", f"{data['target']:,}"),
            ("Independent catalog families", f"{data['families']:,}"), ("Catalog leaves", f"{data['leaves']:,}"),
            ("Level-1 branches", data["branches"]),
            ("Languages", ", ".join(f"{key} · {count:,}" for key, count in data["languages"].items())),
        ]) + "<p>These are catalog-grounded synthetic variants. Actual model updates are reported separately.</p>"))
    scaled = next((entry["retrieval_scale"] for entry in reversed(phases) if "retrieval_scale" in entry), {})
    if scaled:
        metrics = []
        for cohort, result in scaled.items():
            for method, scores in result["policies"].items():
                total = scores.get("eligible", 0)
                recall = (f"{scores['exact_at_8']:,} / {total:,} · {scores['exact_at_8'] / total:.2%}"
                          if total else "Unreviewed references")
                metrics.append((cohort.replace("_", " "), method.replace("_", " "), f"{result['records']:,}",
                                f"{result['groups']:,}", f"{scores['with_candidates']:,}", recall))
        sections.append(("25,000-record development panels", table(
            ("Scope", "Candidate index", "Records measured", "Groups", "Candidate list produced", "Exact candidate recall at 8"),
            metrics,
        ) + "<p>The synthetic panel uses catalog-caption variants. The DirtyInput panel measures menu availability. "
            "These results describe candidate retrieval before model classification.</p>"))
    batches = next((entry["batch_pilot"] for entry in reversed(phases) if "batch_pilot" in entry), {})
    if batches:
        sections.append(("Model inference throughput pilot", table(("Measure", "Value"), [
            ("Paired evaluated products", f"{batches['records']} / {batches['target']}"),
            ("Batch width", batches["batch_width"]),
            ("Matching status and exact label", f"{batches['matching_status_and_leaf']} / {batches['records']}"),
            ("Sequential scoring seconds", round(batches["sequential_seconds"], 2)),
            ("Batched scoring seconds", round(batches["batch_seconds"], 2)),
        ])))
    measurements = []
    for entry in phases:
        status = entry.get("scores", {})
        for panel, arms in status.items():
            for method, metric in arms.items():
                eligible, correct = metric.get("eligible", 0), metric.get("correct", 0)
                if eligible:
                    measurements.append((f"{panel} · {method}", eligible, correct, metric))
    if measurements:
        sections.append(("Measured classification quality", chart([
            (name, correct / eligible, f"{correct}/{eligible}")
            for name, eligible, correct, _ in measurements
        ]) + table(("Evaluation panel and policy", "Exact", "Wrong", "Issued", "Exact offered",
                    "Appropriate review", "Median seconds"), [
            (name, f"{correct}/{eligible}", metric.get("wrong", 0), metric.get("issued", 0),
             metric.get("eligible_candidate", 0), f"{metric.get('reviewed', 0)}/{metric.get('controls', 0)}",
             metric.get("median_seconds", "—"))
            for name, eligible, correct, metric in measurements
        ]) + "<p>Golden Synthetic uses authored catalog references. Native samples describe provisional evidence where available.</p>"))
    if fits := [entry["training"] for entry in phases if "training" in entry]:
        fit = fits[-1]
        sections.append(("Model training", table(("Measure", "Value"), list(fit.items()))))
    if reviews := [entry["review"] for entry in phases if entry.get("review")]:
        sections.append(("Teacher review", bullets([
            item for review in reviews for item in (review["decision"], review["assessment"], *review["examples"])
        ])))
    for label, key in (("Source evidence inventory", "breadth_profile"),
                       ("New datasets", "breadth_datasets"),
                       ("Measured ingestion", "ingestion_metrics"),
                       ("Hill-climb measurements", "hill_metrics")):
        measured = [(entry["id"], key_name, value) for entry in phases
                    for key_name, value in entry.get(key, {}).items()
                    if isinstance(value, (int, str, float))]
        if measured:
            sections.append((label, table(("Run", "Measure", "Value"), measured)))
    if progress.get("final"):
        sections.insert(0, ("Session outcome", bullets(progress["final"]["report"])))
        for dimension, groups in progress["final"].get("archive_replay_breakdowns", {}).items():
            sections.append((f"Matched archive by {dimension}", table(
                ("Group", "Eligible", "Historical exact", "Current exact", "Exact offered now", "Controls reviewed now"),
                [(name, row["eligible"], row["historical_exact"], row["current_exact"], row["current_offered"],
                  f"{row['current_reviewed']}/{row['controls']}") for name, row in groups.items()],
            )))
    sections.insert(0, ("Overview", "<p><a href='../CurrentState/index.html'>Open the progress dashboard</a></p>"))
    draft = report.with_suffix(".tmp")
    render(draft, "EZ-base classification", progress["phase"], sections)
    if progress["status"] not in TERMINAL:
        draft.write_text(draft.read_text().replace("<title>", "<meta http-equiv='refresh' content='10'><title>", 1))
    draft.replace(report)


def save(progress, archive=False):
    progress["updated_at"] = now()
    write_json(PROGRESS, progress)
    if archive:
        write_json(ARCHIVE, progress)
    render_session(progress)


def update_current(**values):
    progress = read_json(PROGRESS)
    progress["current"].update(values)
    if "phase" in values:
        progress["phase"] = values["phase"]
    save(progress)


def catalog_refresh(refresh, source, state, retain_pinned):
    refreshed = read_json(refresh) if refresh is not None else source
    if (refreshed["version"], refreshed["snapshot_sha256"]) == (source["version"], source["snapshot_sha256"]):
        return refreshed
    if not retain_pinned:
        raise ValueError("A new catalog revision needs review before selecting the session snapshot")
    snapshot_name = f"{refreshed['version']}.json.gz"
    if refreshed["snapshot"] != snapshot_name:
        raise ValueError("The refreshed catalog manifest names an unexpected snapshot")
    candidate = refresh.parent / snapshot_name
    if digest(candidate) != refreshed["snapshot_sha256"]:
        raise ValueError("The refreshed catalog snapshot changed")
    with gzip.open(CATALOG, "rt", encoding="utf-8") as current, gzip.open(candidate, "rt", encoding="utf-8") as new:
        pinned, latest = json.load(current), json.load(new)
    if latest["languages"] != pinned["languages"] or latest["system"] != pinned["system"]:
        raise ValueError("The refreshed catalog changed language or system contracts")
    old, new = pinned["nodes"], latest["nodes"]
    added, removed = new.keys() - old.keys(), old.keys() - new.keys()
    renamed = {key for key in old.keys() & new.keys() if old[key] != new[key]}
    affected = {"/".join(path.split("/")[:3]) for path in added | removed | renamed}
    exclusions = read_json(TASK / state["datasets"]["million_training_exclusions"])
    dataset = read_json(TASK / state["datasets"]["catalog_expanded_training"])
    protected = affected & set(exclusions["family_ids"])
    training_overlap = affected & set(dataset["family_ids"])
    return {**refreshed, "comparison": {
        "retained_experimental_version": source["version"], "added_paths": sorted(added),
        "removed_paths": sorted(removed), "changed_descriptions": sorted(renamed),
        "protected_affected_families": sorted(protected),
        "affected_training_families": sorted(training_overlap),
        "affected_families": sorted(affected),
        "refresh_manifest": str(refresh.resolve().relative_to(ROOT)), "refresh_manifest_sha256": digest(refresh),
        "comparison_scope": "The existing catalog remains pinned for reproducible experiments. "
                            "Any affected training or evaluation data requires review before migration.",
    }}


def verified_additional_profiles(current, original_profiles, state, supplied_profiles):
    original = {f"DirtyInputData/{name}" for name in original_profiles}
    if not original <= current.keys():
        raise ValueError("The original DirtyInput archive inventory needs a fresh count")
    extra = current.keys() - original
    if supplied_profiles is None and extra and state["sessions"]:
        previous = read_json(TASK / state["sessions"][-1]["evaluation"]).get("additional_input_profiles", {})
        supplied_profiles = {name: previous[name] for name in sorted(extra & previous.keys())}
    profiles = supplied_profiles or {}
    if set(profiles) != extra or any(profile["sha256"] != current[name] for name, profile in profiles.items()):
        raise ValueError("Additional test inputs need a current verified profile")
    return profiles


def index_catalogs(state, refresh, refreshed):
    from lancedb_catalog import build_index

    selection = state["model_selection"]["latest_catalog_coverage"]
    coverage_path = ROOT / selection["path"]
    if digest(coverage_path) != selection["sha256"]:
        raise ValueError("The preview catalog manifest changed")
    configuration = read_json(coverage_path)["configuration"]
    config_path = ROOT / configuration["path"]
    if digest(config_path) != configuration["sha256"]:
        raise ValueError("The preview catalog configuration changed")
    config = read_json(config_path)
    pinned = config["current_catalog"]
    generations = {"preview": build_index(CATALOG_INDEX, ROOT / pinned, config["inputs"][pinned])}
    if refresh is not None:
        expected = f"{identifier(refreshed['version'])}.json.gz"
        if refreshed["snapshot"] != expected:
            raise ValueError("The publisher manifest names an unexpected snapshot")
        generations["publisher"] = build_index(CATALOG_INDEX, refresh.parent / expected, refreshed["snapshot_sha256"])
    elif (catalogs := CATALOG_INDEX / "selected.json").exists():
        previous = read_json(catalogs)
        if "publisher" in previous:
            generations["publisher"] = previous["publisher"]
    write_json(CATALOG_INDEX / "selected.json", generations)
    return generations


def start(budget=1800, refresh=None, *, authorized_budget_seconds=None, retain_pinned_catalog=False,
          additional_input_profiles=None, run_limit_seconds=None, lancedb_catalog=False):
    if budget <= 0 or (budget > 10800 and authorized_budget_seconds != budget):
        raise ValueError("A session beyond three hours requires the matching user-authorized budget")
    if run_limit_seconds is not None and not 0 < run_limit_seconds <= budget:
        raise ValueError("The per-run limit must be positive and within the session budget")
    if PROGRESS.exists():
        raise FileExistsError(PROGRESS)
    initial = prepare(TASK)
    state = initial["state"]
    if initial["spec_changed"] or state.get("active_session"):
        raise ValueError("The task specification must be versioned and any active session reviewed")
    if digest(RELEASE / "manifest.json") != RELEASE_HASH:
        raise ValueError("The sealed parser and model reference changed")
    reference = verify(RELEASE)["models"][0]
    source = read_json(CATALOG.with_suffix("").with_suffix(".source.json"))
    if source["snapshot_sha256"] != digest(CATALOG):
        raise ValueError("The normalized official catalog has changed")
    for locale, code in {"nl-NL": "NL", "de": "DE", "en": "EN", "fr": "FR"}.items():
        if digest(TASK / "references/raw" / f"{code}.xlsx") != source["sources"][locale]["sha256"]:
            raise ValueError("An official source workbook changed after normalization")
    refreshed = catalog_refresh(refresh, source, state, retain_pinned_catalog)

    sys.path.insert(0, str(RELEASE))
    from runtime.supplier_input import iter_file_products

    inventory = read_json(PROFILE_RECEIPT)["source_profile"]
    current = initial["input_fingerprints"]
    extra = verified_additional_profiles(current, inventory, state, additional_input_profiles)
    for name, profile in inventory.items():
        path = INPUT / name
        if current[f"DirtyInputData/{name}"] != profile["sha256"]:
            raise ValueError(f"The source requires a fresh full count: {name}")
        stream = iter_file_products(path, path.suffix.lower())
        try:
            products = list(islice(stream, 8))
        finally:
            stream.close()
        profile.update(ingestion_sample=len(products),
                       identified_sample=sum(bool(item.product_id) and not item.reason for item in products),
                       observed_languages=sorted({item.language for item in products}),
                       normalized_bytes=path.stat().st_size)
    total = sum(row["articles"] for row in inventory.values())
    memory = subprocess.run(["/usr/sbin/sysctl", "-n", "hw.memsize"], text=True, capture_output=True).stdout.strip()
    opened = datetime.now(timezone.utc)
    progress = {
        "session": SESSION, "task": state["task_id"], "task_version": state["task_version"],
        "framework_version": state["framework_version"], "spec_sha256": state["spec_sha256"],
        "specification_commit": git("log", "-1", "--format=%H", "--",
                                    (TASK / "TASK_SPEC.md").relative_to(ROOT).as_posix()),
        "starting_commit": git("rev-parse", "HEAD"),
        "source_profile_origin": PROFILE_RECEIPT.relative_to(ROOT).as_posix(),
        "source_profile_origin_sha256": digest(PROFILE_RECEIPT), "source_profile": inventory,
        "additional_input_profiles": extra,
        "input_fingerprints": current, "changes": initial["changes"], "source_articles": total,
        "synthetic_target": (total + 9) // 10, "catalog": source, "catalog_refresh": refreshed, "model": reference,
        "stable_at_start": state["stable_release"], "budget_seconds": budget, "review_interval_seconds": 900,
        "authorized_budget_seconds": authorized_budget_seconds,
        "started_at": opened.isoformat(), "deadline": (opened + timedelta(seconds=budget)).isoformat(),
        "phase": "Teacher reviewing the freshly verified source inventory", "status": "ready",
        "environment": {"machine": platform.machine(), "cpu_threads": os.cpu_count(), "ram_bytes": int(memory) if memory else None,
                        "platform": platform.platform(), "python": platform.python_version(),
                        "free_disk_bytes": shutil.disk_usage(TASK).free, "acceleration": "Apple MPS tested in the previous task",
                        "network": "Four publisher downloads verified"},
        "runs": [],
    }
    if run_limit_seconds is not None:
        progress["run_limit_seconds"] = run_limit_seconds
    if lancedb_catalog or (CATALOG_INDEX / "selected.json").exists():
        progress["lancedb_catalogs"] = index_catalogs(state, refresh, refreshed)
    FOLDER.mkdir(exist_ok=False, parents=True)
    write_json(TASK / f"experiments/sessions/{SESSION}-start.json", progress)
    state["active_session"] = {"id": SESSION, "deadline": progress["deadline"],
                               "evaluation": ARCHIVE.relative_to(TASK).as_posix(),
                               "report": (REPORTS / f"session-{SESSION}.html").relative_to(TASK).as_posix()}
    write_json(STATE, state)
    save(progress, archive=True)
    print("Deadline (UTC)", progress["deadline"], "articles", total, "target", progress["synthetic_target"])


def launch(config_path, *, single_run=False):
    progress = read_json(PROGRESS)
    if progress["status"] != "ready" or any("review" not in entry for entry in progress["runs"]):
        raise ValueError("Review the preceding run before launching another")
    if (single_run or progress.get("single_run")) and progress["runs"]:
        raise ValueError("This Teacher session permits one run")
    config = read_json(config_path)
    for relative, checksum in config.get("implementations", {}).items():
        implementation = (TASK / relative).resolve()
        if not implementation.is_relative_to(TASK) or digest(implementation) != checksum:
            raise ValueError(f"Experiment implementation changed: {relative}")
    deadline = datetime.fromisoformat(progress["deadline"])
    remaining = (deadline - datetime.now(timezone.utc)).total_seconds()
    if remaining < 25:
        raise TimeoutError("The authorized session cannot fit another run")
    if single_run:
        progress["single_run"] = True
    progress.update(status="running", phase=config["hypothesis"], current={
        "id": config["id"], "hypothesis": config["hypothesis"], "status": "running"
    })
    save(progress)
    try:
        limit = progress.get("run_limit_seconds", progress["budget_seconds"] if single_run else 895)
        run(TASK, config, SESSION, budget_seconds=progress["budget_seconds"],
            authorized_budget_seconds=progress.get("authorized_budget_seconds"),
            run_limit_seconds=min(config.get("run_limit_seconds", limit), limit, int(remaining)),
            wall_deadline=deadline)
    finally:
        progress = read_json(PROGRESS)
        path = TASK / "experiments/runs" / f"{config['id']}.json"
        journal = read_json(path) if path.exists() else {"status": "preflight_failed", "elapsed_seconds": 0}
        progress["runs"].append({**progress.pop("current"), "run_status": journal["status"],
                                 "status": "awaiting_review", "elapsed_seconds": journal["elapsed_seconds"]})
        progress.update(status="awaiting_review", phase="Teacher review checkpoint")
        save(progress, archive=True)


def review(path):
    progress = read_json(PROGRESS)
    decision = read_json(path)
    if progress["status"] != "awaiting_review" or progress["runs"][-1]["id"] != decision["id"]:
        raise ValueError("Review must address the last completed run")
    progress["runs"][-1].update(review=decision, status=progress["runs"][-1]["run_status"])
    progress.update(status="ready", phase=decision["decision"])
    save(progress, archive=True)


def finish(path):
    progress = read_json(PROGRESS)
    if progress["status"] != "ready" or any("review" not in entry for entry in progress["runs"]):
        raise ValueError("Review all experiments before closing")
    final = read_json(path)
    progress.update(status="completed", phase="Session completed at a Teacher review checkpoint",
                    finished_at=now(), final=final)
    state = read_json(STATE)
    state.pop("active_session")
    state.update(input_fingerprints=progress["input_fingerprints"],
                 reference_fingerprints=file_inventory(TASK / "references"),
                 experiments=[*state["experiments"], *(f"experiments/runs/{item['id']}.json" for item in progress["runs"])],
                 evaluations=[*state["evaluations"], ARCHIVE.relative_to(TASK).as_posix()],
                 datasets={**state["datasets"], **final["datasets"]},
                 checkpoints=[*state["checkpoints"], *final.get("checkpoints", [])],
                 known_problems=final["known_problems"], next_steps=final["next_steps"])
    state["dataset_manifest_fingerprints"] = {
        Path(location).relative_to("datasets").as_posix(): digest(TASK / location)
        for location in state["datasets"].values() if location.endswith(".manifest.json")
    }
    state["sessions"].append({
        "id": SESSION, "started_at": progress["started_at"], "finished_at": progress["finished_at"],
        "evaluation": ARCHIVE.relative_to(TASK).as_posix(),
        "report": (REPORTS / f"session-{SESSION}.html").relative_to(TASK).as_posix(),
        "experimental_seconds": sum(item["elapsed_seconds"] for item in progress["runs"]), "status": "completed"
    })
    write_json(STATE, state)
    index = read_json(INDEX)
    index["tasks"][state["task_id"]].update(status="experimental", latest_session=SESSION)
    write_json(INDEX, index)
    save(progress, archive=True)


if __name__ == "__main__":
    action = sys.argv[1]
    if action == "start":
        from argparse import ArgumentParser

        parser = ArgumentParser(description="Start a manually reviewed Teacher session")
        parser.add_argument("budget", nargs="?", type=int, default=1800)
        parser.add_argument("refresh", nargs="?", type=Path)
        parser.add_argument("--authorized-budget-seconds", type=int)
        parser.add_argument("--run-limit-seconds", type=int)
        parser.add_argument("--retain-pinned-catalog", action="store_true")
        parser.add_argument("--additional-input-profiles", type=Path)
        parser.add_argument("--lancedb-catalog", action="store_true", help="Prepare versioned LanceDB indexes")
        options = parser.parse_args(sys.argv[2:])
        start(options.budget, options.refresh, authorized_budget_seconds=options.authorized_budget_seconds,
              retain_pinned_catalog=options.retain_pinned_catalog,
              additional_input_profiles=read_json(options.additional_input_profiles) if options.additional_input_profiles else None,
              run_limit_seconds=options.run_limit_seconds, lancedb_catalog=options.lancedb_catalog)
    elif action == "dashboard":
        state = read_json(STATE)
        active = state.get("active_session")
        path = (FOLDER.parent / identifier(active["id"]) / "progress.json" if active
                else TASK / state["sessions"][-1]["evaluation"])
        render_session(read_json(path), dashboard_only=True)
    elif action == "launch":
        from argparse import ArgumentParser

        parser = ArgumentParser(description="Launch one bounded Teacher experiment")
        parser.add_argument("config", type=Path)
        parser.add_argument("--single-run", action="store_true")
        options = parser.parse_args(sys.argv[2:])
        launch(options.config, single_run=options.single_run)
    else:
        {"review": review, "finish": finish}[action](Path(sys.argv[2]))
