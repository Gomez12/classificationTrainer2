"""Record the one-hour translation refinement and its matched confirmation."""

import argparse
from collections import Counter
from datetime import datetime, timezone
from html import escape
from pathlib import Path
import re

from framework.methodology.state import ROOT, digest, prepare, read_json, write_json
from framework.reporting.html import render, table

from five_leakage import ancestry, check, indexes
from five_report import confirm_scores, view_sections
from full30_report import write_state


TASK = ROOT / "tasks/translation"
IDENTIFIER = "teacher-translation-refine-1h-20261202"
SESSION = TASK / "assets/sessions" / IDENTIFIER
DASHBOARD = TASK / "deliverables/CurrentState"
PREVIOUS = '<a href="teacher-translation-5h-20261202.html">Five-hour CUDA session</a>'


def stages():
    runs = {}
    for path in sorted(SESSION.glob("*.json"), key=lambda path: path.stat().st_mtime):
        value = read_json(path)
        if value.get("stage") == path.stem and {"results", "seconds"} <= value.keys():
            runs[path.stem] = value
    return runs


def manual_sections(reviews):
    sections = []
    for name, review in reviews.items():
        sections.append((name, table(
            ("Criterion", "Requests", "Starting adapter", "Challenger", "Change", "95% group bootstrap"),
            confirm_scores(review),
        )))
        targets = {}
        for direction, score in review["results"]["meaning"]["directions"].items():
            target = direction.split("-")[1]
            targets.setdefault(target, Counter()).update(score["correct"], requests=score["requests"])
        sections.append((f"{name} by target language", table(
            ("Target", "Requests", "Starting adapter", "Challenger"),
            [(target, counts["requests"], counts["expanded"], counts["candidate"])
             for target, counts in sorted(targets.items())],
        )))
        sections.append((f"{name} by direction", table(
            ("Criterion", "Direction", "Requests", "Starting adapter", "Challenger"),
            [(metric, direction, counts["requests"], counts["correct"]["expanded"], counts["correct"]["candidate"])
             for metric, scores in review["results"].items() for direction, counts in scores["directions"].items()],
        )))
    return sections


def current(note, runs, window):
    sections = [("Window (UTC)", table(("Start", "End"), [(window["start"], window["end"])])),
                ("Previous session", PREVIOUS)]
    active = read_json(SESSION / "current-run.json")
    if active["state"] == "running":
        log = SESSION / f'{active["stage"]}.log'
        matches = re.findall(r"^Update (\d+), (\d+) exposures, loss ([\d.]+)$",
                             log.read_text() if log.exists() else "", flags=re.MULTILINE)
        if matches:
            sections.insert(1, ("Latest recorded fit update", table(
                ("Run", "Updates", "Exposures", "Latest batch loss"), [(active["stage"], *matches[-1])],
            )))
    render(DASHBOARD / "index.html", "Context-aware translation", note, [
        *sections, *view_sections(runs, SESSION, "Starting adapter"),
    ])


def lock_selection(candidate, runs):
    destination = SESSION / "selection-lock.json"
    if destination.exists() or candidate not in runs or not runs[candidate]["training"]:
        raise ValueError("Select one completed training run before confirmation")
    history = []
    files = set()
    parent = candidate
    while parent in runs:
        if parent in history or not runs[parent]["training"]:
            raise ValueError("Invalid refinement ancestry")
        history.append(parent)
        run = runs[parent]
        for relative in run["fit_files"]:
            path = ROOT / relative
            if not path.is_relative_to(TASK) or digest(path) != run["inputs"][relative]:
                raise ValueError(f"Changed fit data: {relative}")
            files.add(path)
        parent = run["parent"]
    if parent != "supplier-base-iate-v1":
        raise ValueError("The candidate must continue the starting adapter")
    previous, fit = ancestry(parent)
    frozen = read_json(SESSION / "confirmation-panel-lock.json")["panels"]
    if any(digest(ROOT / name) != expected for name, expected in frozen.items()):
        raise ValueError("A frozen panel changed")
    audit = check([ROOT / name for name in frozen], *indexes(files | fit))
    if any(values for findings in audit.values() for values in findings.values()):
        raise ValueError(f"Confirmation cases overlap model ancestry: {audit}")
    run = runs[candidate]
    write_json(destination, {
        "candidate": candidate, "adapter": run["training"]["files"], "model": run["model"],
        "locked_at": datetime.now(timezone.utc).isoformat(), "ancestry": history + previous,
        "separation": audit, "decode": "sequential-greedy", "protocol_sha256": digest(SESSION / "selection-protocol.md"),
    })
    print(destination)


def finish(report, runs, window):
    start, end = (datetime.fromisoformat(window[key]) for key in ("start", "end"))
    now = datetime.now(timezone.utc)
    if now < end or (end - start).total_seconds() != 3600:
        raise ValueError("The full one-hour window has not elapsed")
    decision = read_json(SESSION / "decision.json")
    selection = read_json(SESSION / "selection-lock.json")
    locked = read_json(SESSION / "confirmation-panel-lock.json")
    final = runs[decision["confirmation"]]
    chosen = runs[selection["candidate"]]
    if (final["parent"] != selection["candidate"] or chosen["training"]["files"] != selection["adapter"]
        or final["reference_stage"] != "supplier-base-iate-v1" or final["model"] != selection["model"]
        or datetime.fromisoformat(selection["locked_at"]) >= datetime.fromisoformat(final["started_at"])):
        raise ValueError("Confirmation did not use the locked adapters")
    for relative, expected in locked["panels"].items():
        path = ROOT / relative
        if digest(path) != expected or final["inputs"].get(relative) != expected:
            raise ValueError(f"Changed frozen panel: {relative}")
    transfer = read_json(SESSION / "german-transfer-lock.json")
    followup = runs[transfer["stage"]]
    if (followup["parent"] != selection["candidate"] or followup["reference_stage"] != final["reference_stage"]
        or followup["model"] != selection["model"]
        or digest(ROOT / transfer["relative"]) != transfer["sha256"]
        or followup["inputs"].get(transfer["relative"]) != transfer["sha256"]
        or datetime.fromisoformat(transfer["locked_at"]) >= datetime.fromisoformat(followup["started_at"])):
        raise ValueError("German supplier transfer did not use the separately frozen panel and adapters")
    reviews = {}
    for name, entry in decision["reviews"].items():
        review = read_json(SESSION / entry["file"])
        predictions_sha = digest(SESSION / f'{entry.get("stage", decision["confirmation"])}-outputs.json')
        if (review["predictions_sha256"] != predictions_sha or review["panel"] != entry["panel"]
            or any(item["requests"] != entry["requests"] for item in review["results"].values())
            or review["annotations_sha256"] != digest(SESSION / entry["annotations"])):
            raise ValueError(f"Unmatched blind review: {name}")
        reviews[name] = review

    bundle = ROOT / decision["retained_bundle"]
    validation = read_json(SESSION / "retained-cli-smoke.json")
    if (not bundle.is_relative_to(TASK) or not validation["passed"] or len(validation["requests"]) != 3
        or validation["invalid_requests_rejected"] != 1 or validation["bundle_sha256"] != digest(bundle)):
        raise ValueError("The retained bundle did not pass its command-line recheck")

    prepared = prepare(TASK)
    state = prepared["state"]
    output = TASK / "experiments/evaluations" / f"{IDENTIFIER}.json"
    relative = output.relative_to(ROOT).as_posix()
    write_json(output, {
        "id": IDENTIFIER, "window": window, "recorded_at": now.isoformat(), "elapsed_seconds": 3600,
        "task_version": state["task_version"], "framework_version": state["framework_version"],
        "task_spec_sha256": prepared["current_spec_sha256"],
        "stages": runs, "decision": decision, "selection": selection, "confirmation_lock": locked,
        "reviews": reviews, "german_transfer_lock": transfer, "report_sha256": digest(report),
        "curriculum_manifest": read_json(SESSION / "curriculum-manifest.json"),
        "review_rubric_sha256": digest(SESSION / "blind-rubric.md"),
        "cli_validation": validation,
        "preparation_changes": read_json(SESSION / "preparation.json")["changes"],
        "training_exposures": sum(run["training"]["exposures"] for run in runs.values() if run["training"]),
        "cuda_run_seconds": round(sum(run["seconds"] for run in runs.values()), 2),
    })
    comparisons = manual_sections(reviews)
    render(DASHBOARD / f"{IDENTIFIER}.html", "One-hour translation refinement",
           "Paired confirmation against the strongest adapter from the preceding session.", [
               *comparisons, *view_sections(runs, SESSION, "Starting adapter"),
               ("Teacher review", "<pre style='white-space:pre-wrap'>" + escape(report.read_text()) + "</pre>"),
               ("Previous session", PREVIOUS),
           ])
    bundle_link = "../agenttrained/model/" + bundle.name
    render(DASHBOARD / "index.html", "Context-aware translation", "One-hour CUDA refinement completed.", [
        ("Latest session", f'<a href="{IDENTIFIER}.html">One-hour CUDA refinement</a>'),
        *comparisons[:2],
        ("Selected local experimental model", f'<a href="{bundle_link}">CLI bundle manifest</a>'),
        ("Previous session", PREVIOUS),
    ])
    state["sessions"] = [entry for entry in state["sessions"] if entry["id"] != IDENTIFIER]
    state["sessions"].append({"id": IDENTIFIER, "status": "completed", "record": relative})
    state["experiments"] = [entry for entry in state["experiments"] if entry["receipt"] != relative]
    state["experiments"].extend({"stage": name, "receipt": relative} for name in runs)
    state["evaluations"] = [entry for entry in state["evaluations"] if entry != relative] + [relative]
    state["checkpoints"] = [entry for entry in state["checkpoints"] if f"/{IDENTIFIER}/" not in entry["checkpoint"]]
    state["checkpoints"].extend(run["training"] for run in runs.values() if run["training"])
    state["one_hour_refinement"] = {"checkpoint": chosen["training"]["checkpoint"], "evaluation": relative, **decision}
    state["next_steps"] = decision["next_steps"]
    for key in ("input_fingerprints", "reference_fingerprints", "dataset_manifest_fingerprints"):
        state[key] = prepared[key]
    write_state(TASK / "TASK_STATE.json", state)
    print(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group(required=True)
    options.add_argument("--live")
    options.add_argument("--lock")
    options.add_argument("--final", type=Path)
    args = parser.parse_args()
    window = read_json(SESSION / "window.json")
    runs = stages()
    if args.live:
        current(args.live, runs, window)
    elif args.lock:
        lock_selection(args.lock, runs)
    else:
        finish(args.final, runs, window)


if __name__ == "__main__":
    main()
