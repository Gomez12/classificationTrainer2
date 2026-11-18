"""Run twenty authorized Teacher intervals and preserve their decisions and evaluation evidence."""

import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path
import subprocess
import sys
from time import monotonic, sleep

from long_trial import BUNDLE, DEV_AUDIT, HOLDOUT, PLANS, REPLAY, ROOT, SYNTHETIC, TASK, page
from framework.experiments.runner import now, run
from framework.methodology.state import VERSION, digest, identifier, prepare, read_json, write_json


INTERVAL = 900
ROUNDS = 20
BUDGET = INTERVAL * ROUNDS
VARIANTS = [
    ("retrieval", "Balance title and full-evidence rank fusion", {"title_weight": 1.15}),
    ("retrieval", "Preserve score differences while combining title and full evidence", {"title_weight": 1.15, "score_fusion": True}),
    ("retrieval", "Give the article name a distinct retrieval view", {"title_weight": 1.15, "name_weight": 0.8}),
    ("retrieval", "Boost paths supported by explicit product head words", {"title_weight": 1.15, "head_boost": 0.2}),
    ("retrieval", "Reduce title dominance when specifications distinguish subtypes", {"title_weight": 0.50}),
    ("retrieval", "Improve shortlist recall with ten candidates", {"window": 10}),
    ("retrieval", "Limit consecutive siblings to expose other families", {"siblings": 2}),
    ("retrieval", "Balance family diversity with twelve available candidates", {"siblings": 3, "window": 12}),
    ("safety", "Require a larger margin before issuing an unsupported leaf", {"margin": 1.35}),
    ("safety", "Remove the lexical discount applied to the abstention option", {"abstain_cap": 0.0}),
    ("safety", "Require agreement when candidate order is reversed", {"consensus": True}),
    ("safety", "Explicitly separate accessories from the articles they fit", {"instruction": "\nReject candidates whose product type or accessory role conflicts with the article evidence."}),
    ("safety", "Ask for differentiating evidence on material and form", {"instruction": "\nChoose X if distinguishing material, shape or function is required and absent from the article evidence."}),
    ("coverage", "Reduce lexical influence to let semantic evidence re-rank candidates", {"lexical_weight": 0.55}),
    ("coverage", "Test a less conservative margin with the selected retrieval behavior", {"margin": 0.7}),
    ("coverage", "Use a compact product-first prompt while keeping full retrieval evidence", {"prompt_cap": 525}),
    ("coverage", "Preserve more specifications in the compact prompt", {"prompt_cap": 925}),
    ("safety", "Limit the discount on abstention while requiring positive type evidence", {"abstain_cap": 0.8, "head_boost": 0.15}),
]


def scores(row):
    syn = row.get("synthetic", {})
    audit = row.get("audit", {})
    return (syn.get("correct", 0), audit.get("compatible", 0), -audit.get("different_type", 0),
            syn.get("appropriate_abstentions", 0))


def gate(before, after, synthetic_count, audit_count):
    syn, audit = after.get("synthetic", {}), after.get("audit", {})
    old = scores(before)
    new = scores(after)
    return (
        syn.get("cases", 0) == synthetic_count and audit.get("cases", 0) == audit_count
        and before.get("synthetic", {}).get("cases", 0) == synthetic_count
        and before.get("audit", {}).get("cases", 0) == audit_count
        and not (syn.get("error") or audit.get("error"))
        and all(new_value >= old_value for new_value, old_value in zip(new, old))
    )


def next_variant(remaining, progress):
    if not progress["rounds"]:
        return remaining.pop(0)
    last = progress["rounds"][-1].get("metrics", {}).get("challenger", {})
    audit, syn = last.get("audit", {}), last.get("synthetic", {})
    priority = "safety" if audit.get("different_type", 0) >= 4 else (
        "retrieval" if syn.get("eligible", 0) - syn.get("shortlist_hits", 0) >= 5 else "coverage")
    position = next((index for index, variant in enumerate(remaining) if variant[0] == priority), 0)
    return remaining.pop(position)


def sleep_to(deadline):
    while (remaining := deadline - monotonic()) > 0:
        sleep(min(remaining, 20))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", required=True)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--authorized-budget-seconds", type=int, choices=(BUDGET,), required=True)
    parser.add_argument("--commit", action="store_true")
    args = parser.parse_args()
    session = identifier(args.session)
    folder = ROOT / ".artifacts" / session
    folder.mkdir(parents=True, exist_ok=False)
    report = TASK / "deliverables/CurrentState" / f"session-{session}.html"
    dashboard = report.with_name("index.html")
    session_dir = TASK / "experiments/sessions"
    sources = read_json(args.sources)
    baseline = read_json(BUNDLE / "manifest.json")
    if sources["version"] != baseline["catalog"]["version"]:
        raise ValueError("The source catalog changed. Impact assessment is required before comparing variants.")
    prepared = prepare(TASK)
    if prepared["spec_changed"] or prepared["changes"]["inputs"] or prepared["changes"]["dataset_manifests"]:
        raise ValueError("Task or input fingerprints changed since the paired study. Reconcile the replay before starting.")
    if any(read_json(path).get("status") == "running" for path in (TASK / "experiments/runs").glob("*.json")):
        raise RuntimeError("Another experiment is running")
    dev_audit = DEV_AUDIT
    provenance = {
        str(path.relative_to(ROOT)): digest(path) for path in (
            REPLAY, dev_audit, HOLDOUT, SYNTHETIC / "v1.jsonl", SYNTHETIC / "confirmation-v1.jsonl",
            Path(__file__), TASK / "tools/long_trial.py", TASK / "tools/long_search.py", BUNDLE / "manifest.json",
        )
    }
    prepared.update(session_id=session, budget_seconds=BUDGET, authorized_budget_seconds=args.authorized_budget_seconds,
                    iteration_seconds=INTERVAL, planned_rounds=ROUNDS, provenance=provenance,
                    prepared_at=now(), strategy="Improve the shortlist and abstention across paired development data. "
                    "Freeze the chosen policy before the two final evaluations.")
    start_path = session_dir / f"{session}-start.json"
    sources_path = session_dir / f"{session}-sources.json"
    write_json(start_path, prepared)
    write_json(sources_path, sources)
    model = read_json(BUNDLE / "model/reference.json")
    started = datetime.now(timezone.utc)
    progress = {
        "session": session, "status": "running", "phase": "Starting run 1", "rounds": [],
        "started_at": started.isoformat(), "updated_at": started.isoformat(),
        "scheduled_end": (started + timedelta(seconds=BUDGET)).isoformat(),
        "incumbent": {}, "budget_seconds": BUDGET, "iteration_seconds": INTERVAL,
        "framework_version": VERSION, "planned_rounds": ROUNDS,
    }
    live = folder / "progress.json"
    write_json(live, progress)
    page(report, progress)
    content = dashboard.read_text()
    dashboard.write_text(content.replace("</header>",
        f"<p><a href='{report.name}'>Live progress · five-hour Teacher session</a></p></header>", 1))
    remaining = VARIANTS.copy()
    archived = []
    final_policy = {}
    start = monotonic()

    try:
        for index in range(1, ROUNDS + 1):
            deadline = start + index * INTERVAL
            for path, checksum in provenance.items():
                if digest(ROOT / path) != checksum:
                    raise ValueError(f"Frozen session input changed: {path}")
            if index <= 18:
                axis, hypothesis, change = next_variant(remaining, progress)
                reference = progress["incumbent"]
                challenger = {**reference, **change}
                if challenger == reference:
                    challenger = change.copy()
            else:
                if index == 19:
                    tested = [row for row in progress["rounds"] if row.get("metrics")]
                    best = max(tested, key=lambda row: scores(row["metrics"].get("challenger", {}))) if tested else {}
                    final_policy = progress["incumbent"] or best.get("challenger", {})
                    progress["frozen_policy"] = final_policy
                axis = "validation"
                hypothesis = ("Check the frozen selection on the synthetic confirmation suite" if index == 19
                              else "Check the same selection on separate teacher-reviewed supplier groups")
                reference, challenger = {}, final_policy
            run_id = f"{session}-{index:02}"
            configuration = {
                "id": run_id, "round": index, "session": session, "configuration_version": "1.0",
                "planned_seconds": INTERVAL, "axis": axis, "hypothesis": hypothesis,
                "reference": reference, "challenger": challenger,
                "models": [{key: model[key] for key in ("source", "revision")}],
                "frozen_evidence": prepared["provenance"],
            }
            local_spec = folder / f"spec-{index:02}.json"
            command = ["{python}", "tools/long_trial.py", "--spec", str(local_spec),
                       "--model-dir", "{root}/" + model["download_path"], "--deadline", str(deadline)]
            configuration["command"] = [*command[:-1], "{interval_deadline}"]
            config_file = TASK / "experiments/configs" / f"{run_id}.json"
            write_json(local_spec, configuration)
            write_json(config_file, configuration)
            archived.append(config_file)
            progress.update(phase=f"Run {index} · {hypothesis}", updated_at=now())
            write_json(live, progress)
            page(report, progress)
            journal = None
            if (per_run := deadline - monotonic() - 5) > 0:
                journal = run(TASK, {**configuration, "command": command}, session, budget_seconds=BUDGET,
                              authorized_budget_seconds=args.authorized_budget_seconds, run_limit_seconds=per_run)
            result = folder / f"result-{index:02}.json"
            summary = read_json(result) if result.exists() else {
                "round": index, "hypothesis": hypothesis, "metrics": {}, "status": "unmeasured"
            }
            summary.update(reference=reference, challenger=challenger,
                           runtime_seconds=journal["elapsed_seconds"] if journal else 0,
                           journal_status=journal["status"] if journal else "missed_window")
            if journal:
                archived.append(TASK / "experiments/runs" / f"{run_id}.json")
            before, after = (summary["metrics"].get(name, {}) for name in ("reference", "challenger"))
            count_synthetic, count_audit = (32, 28) if index <= 18 else (20, 0) if index == 19 else (0, 22)
            passed = gate(before, after, count_synthetic, count_audit)
            if index <= 18 and passed and scores(after) > scores(before):
                progress["incumbent"] = challenger
                summary["decision"] = "Retain the challenger for development"
            else:
                summary["decision"] = "Passed the fixed comparison" if index >= 19 and passed else "Retain the reference"
            summary["gate_passed"] = passed
            progress["rounds"].append(summary)
            progress.update(phase=f"Run {index} recorded", updated_at=now())
            write_json(live, progress)
            page(report, progress)
            sleep_to(deadline)
        holdouts = progress["rounds"][-2:]
        eligible = all(item["gate_passed"] for item in holdouts) and bool(final_policy)
        progress["release_decision"] = {
            "Experimental policy": "Retained for further evaluation" if eligible else "Retained with mixed or incomplete evidence",
            "Current candidate": baseline["release_id"],
            "Production gate": "Independently verified representative product labels are required for promotion.",
        }
        progress.update(status="completed", phase="All twenty windows closed")
    except Exception as error:
        progress.update(status="interrupted", phase=f"Stopped with {type(error).__name__}: {error}")
        raise
    finally:
        progress.update(updated_at=now(), actual_elapsed_seconds=round(monotonic() - start, 2))
        write_json(live, progress)
        evaluation = TASK / "experiments/evaluations" / f"{session}.json"
        write_json(evaluation, progress)
        page(report, progress)
        state = read_json(TASK / "TASK_STATE.json")
        state["framework_version"] = VERSION
        state["sessions"].append({
            "id": session, "report": report.relative_to(TASK).as_posix(),
            "teacher_evaluation": evaluation.relative_to(TASK).as_posix(),
            "experimental_seconds": round(sum(item["runtime_seconds"] for item in progress["rounds"]), 3),
            "budget_seconds": BUDGET, "prepared_at": prepared["prepared_at"], "finished_at": progress["updated_at"],
            "finished_rounds": len(progress["rounds"]), "status": progress["status"],
        })
        state["experiments"].extend(path.stem for path in archived if path.parent.name == "runs")
        state["evaluations"].append(evaluation.relative_to(TASK).as_posix())
        write_json(TASK / "TASK_STATE.json", state)
        subprocess.run([sys.executable, str(TASK / "tools/report.py")], cwd=ROOT, check=True)
        if args.commit:
            paths = [report, dashboard, evaluation, start_path, sources_path, TASK / "TASK_STATE.json", *archived]
            files = [str(path.relative_to(ROOT)) for path in paths]
            subprocess.run(["git", "add", "--", *files], cwd=ROOT, check=True)
            subprocess.run(["git", "diff", "--cached", "--check", "--", *files], cwd=ROOT, check=True)
            subprocess.run(["git", "commit", "--only", "-m", "Record five-hour Teacher classification session", "--", *files],
                           cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
