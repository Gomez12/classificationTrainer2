"""Orchestrate and close one Teacher session with two fixed iteration windows."""

import argparse
from pathlib import Path
import subprocess
import sys
from time import monotonic, sleep

from title_trial import BUNDLE, PROTOTYPE, ROOT, TASK, save_page
from framework.experiments.runner import now, run
from framework.methodology.state import digest, identifier, prepare, read_json, write_json


def assess(reference, candidate):
    base, test = reference["synthetic"], candidate["synthetic"]
    audit, checked = reference["audit"], candidate["audit"]
    return {
        "paired_complete": base.get("cases", 0) > 0 and audit.get("cases", 0) > 0
        and base["cases"] == test.get("cases") and audit["cases"] == checked.get("cases"),
        "synthetic_exact_preserved": test.get("correct", 0) >= base.get("correct", 0),
        "no_inference_errors": not test.get("error", 0) and not checked.get("error", 0),
        "more_compatible_supplier_types": checked.get("compatible", 0) > audit.get("compatible", 0),
        "fewer_or_equal_different_types": checked.get("different_type", 0) <= audit.get("different_type", 0),
    }


def choose(metrics):
    alternatives = [method for method in ("titles", "guarded") if method in metrics]
    if not alternatives:
        return "guarded"
    def order(method):
        variant = metrics[method]
        audit = variant["audit"]
        return (all(assess(metrics["baseline"], variant).values()), audit.get("compatible", 0),
                -audit.get("different_type", 0), variant["synthetic"].get("correct", 0))
    return max(alternatives, key=order)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", required=True)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--commit", action="store_true")
    args = parser.parse_args()
    session = identifier(args.session)
    work = ROOT / ".artifacts" / session
    work.mkdir(exist_ok=False, parents=True)
    report = TASK / f"deliverables/CurrentState/session-{session}.html"
    directory = TASK / "experiments/sessions"
    state = prepare(TASK)
    sources = read_json(args.sources)
    started_at = now()
    state.update(session_id=session, budget_seconds=1800, iteration_windows=[900, 900], prepared_at=started_at)
    write_json(directory / f"{session}-start.json", state)
    write_json(directory / f"{session}-sources.json", sources)
    progress_path = work / "progress.json"
    progress = {"status": "running", "phase": "Preparing iteration 1", "updated_at": started_at,
                "started_at": started_at, "session": session, "windows": [900, 900], "iterations": []}
    write_json(progress_path, progress)
    save_page(report, progress)
    index = report.with_name("index.html")
    text = index.read_text()
    link = f"<p><a href='{report.name}'>Live progress · Teacher improvement session</a></p>"
    index.write_text(text.replace("</header>", link + "</header>", 1))
    model = read_json(BUNDLE / "model/reference.json")
    audit = PROTOTYPE / "audit.tsv"
    experimental_start = monotonic()
    journals = []
    config_paths = []
    for iteration in (1, 2):
        deadline = experimental_start + 900 * iteration
        run_id = f"{session}-iteration-{iteration}"
        setup = f"{ROOT}/{model['download_path']}"
        command = ["{python}", "tools/title_trial.py", "--session", session,
                   "--iteration", str(iteration), "--model-dir", setup, "--deadline", str(deadline)]
        synthetic = "v1.jsonl" if iteration == 1 else "confirmation-v1.jsonl"
        definition = {
            "id": run_id, "configuration_version": "1.0.0", "window_seconds": 900,
            "hypothesis": "Primary product names prevent unrelated specification terms from dominating the shortlist."
            if iteration == 1 else "The iteration 1 selection retains its advantage on disjoint supplier groups and frozen confirmation labels.",
            "models": [{key: model[key] for key in ("source", "revision")}],
            "datasets": {"audit_sha256": digest(audit), "synthetic_sha256": digest(
                TASK / "datasets/checkdata/goldensynthetic" / synthetic)},
            "command": command,
        }
        config_path = TASK / "experiments/configs" / f"{run_id}.json"
        config_paths.append(config_path)
        write_json(config_path, {**definition, "command": [*command[:-1], "{iteration_deadline}"]})
        result = run(TASK, definition, session, budget_seconds=1800)
        journals.append(result)
        progress = read_json(progress_path)
        measured = next((item for item in progress["iterations"] if item["iteration"] == iteration), None)
        if measured is None:
            measured = {"iteration": iteration, "metrics": {}, "window_seconds": 900}
            progress["iterations"].append(measured)
        measured.update(journal_status=result["status"], runtime_seconds=result["elapsed_seconds"])
        if iteration == 1:
            progress["selection"] = choose(measured["metrics"])
            progress.update(phase="Iteration 1 measured. Frozen holdout begins at minute 15.", updated_at=now())
        write_json(progress_path, progress)
        save_page(report, progress)
        sleep(max(0, deadline - monotonic()))

    metrics = progress["iterations"][-1]["metrics"]
    selected = progress["selection"]
    flags = assess(metrics["baseline"], metrics[selected]) if {"baseline", selected} <= metrics.keys() else {}
    progress.update(status="completed", phase="Both iteration windows finished", updated_at=now(),
                    elapsed_seconds=round(monotonic() - experimental_start, 2),
                    decision={"candidate": selected, "gates": flags,
                              "status": "experimental improvement" if flags and all(flags.values()) else "holdout gate not met"})
    write_json(progress_path, progress)
    saved = TASK / "experiments/evaluations" / f"{session}.json"
    write_json(saved, progress)
    save_page(report, progress)
    task_state = read_json(TASK / "TASK_STATE.json")
    task_state["sessions"].append({
        "id": session, "report": report.relative_to(TASK).as_posix(),
        "teacher_evaluation": saved.relative_to(TASK).as_posix(),
        "experimental_seconds": progress["elapsed_seconds"], "budget_seconds": 1800,
        "prepared_at": started_at, "finished_at": progress["updated_at"],
    })
    task_state["experiments"].extend(item["id"] for item in journals)
    task_state["evaluations"].append(saved.relative_to(TASK).as_posix())
    write_json(TASK / "TASK_STATE.json", task_state)
    subprocess.run([sys.executable, str(TASK / "tools/report.py")], check=True, cwd=ROOT)
    if args.commit:
        paths = [PROTOTYPE, TASK / "tools/title_trial.py", Path(__file__), TASK / "TASK_STATE.json",
                 report, index, saved, *config_paths,
                 *(TASK / "experiments/runs" / f"{item['id']}.json" for item in journals),
                 *(directory / f"{session}-{suffix}.json" for suffix in ("start", "sources"))]
        files = [str(path.relative_to(ROOT)) for path in paths]
        subprocess.run(["git", "add", "--", *files], cwd=ROOT, check=True)
        subprocess.run(["git", "diff", "--cached", "--check", "--", *files], cwd=ROOT, check=True)
        subprocess.run(["git", "commit", "--only", "-m", "Evaluate title-aware retrieval in two timed Teacher iterations", "--", *files],
                       cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
