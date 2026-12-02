"""Render live progress and finalize the five-hour translation session."""

import argparse
from datetime import datetime, timezone
from html import escape
from pathlib import Path
import re

from framework.methodology.state import ROOT, digest, prepare, read_json, write_json
from framework.reporting.html import render, table

from full30_report import write_state


TASK = ROOT / "tasks/translation"
IDENTIFIER = "teacher-translation-5h-20261202"
SESSION = TASK / "assets/sessions" / IDENTIFIER
DASHBOARD = TASK / "deliverables/CurrentState"


def completed_runs():
    found = []
    for file in SESSION.glob("*.json"):
        record = read_json(file)
        if isinstance(record, dict) and record.get("stage") == file.stem and "seconds" in record and "results" in record:
            found.append((file.stat().st_mtime, file.stem, record))
    return {name: record for _, name, record in sorted(found)}


def comparison_rows(runs):
    for name, run in runs.items():
        for panel, arms in run["results"].items():
            for arm, scores in arms.items():
                if "mean_character_similarity" in scores:
                    yield (name, panel, arm, scores["count"], f'{scores["mean_character_similarity"]:.3f}',
                           scores["critical_failures"])


def view_sections(runs):
    training = []
    meaning = []
    for name, run in runs.items():
        fit = run.get("training")
        if fit:
            throughput = fit.get("exposures_per_second")
            training.append((name, fit["groups"], fit["updates"], fit["exposures"], fit["batch_size"],
                             f"{throughput:.1f}" if throughput is not None else "—", f'{run["seconds"]:.1f}'))
        review = SESSION / f"{name}-meaning-development.json"
        if review.is_file():
            evidence = read_json(review)
            scores = evidence["adequate"]
            meaning.append((name, evidence["requests"], len(scores["expanded"]), len(scores["candidate"])))
    sections = [
        ("Supplier-text meaning review", table(("Run", "Reviewed requests", "Reference adequate",
                                                "Candidate adequate"), meaning)),
        ("Completed CUDA training", table(("Run", "Group IDs in pool", "Updates", "Exposures", "Batch",
                                          "Exposures / fit second", "Total seconds"), training)),
        ("Matched comparison", table(("Run", "Panel", "Arm", "Cases", "Character similarity", "Literal-token failures"),
                                     list(comparison_rows(runs)))),
    ]
    context = [
        (name, panel, arm, score["requests"], score["accepted"], score["disjoint_pairs"],
         score.get("both_senses_correct", 0))
        for name, run in runs.items()
        for panel, arms in run.get("context_checks", {}).items()
        for arm, score in arms.items()
    ]
    if context:
        sections.append(("Context disambiguation", table(("Run", "Panel", "Arm", "Requests", "Accepted terms",
                                                           "Sense pairs", "Both senses correct"), context)))
    return sections


def progress(runs, note, window):
    sections = [
        ("Session window (UTC)", table(("Start", "End"), [(window["start"], window["end"])])),
        *view_sections(runs),
        ("Previous session", '<a href="teacher-translation-full30-20261202.html">Full half-hour CUDA session</a>'),
    ]
    current = SESSION / "current-run.json"
    if current.is_file():
        record = read_json(current)
        log = SESSION / f'{record["stage"]}.log'
        if record["state"] == "running" and log.is_file():
            measurements = re.findall(r"^Update (\d+), (\d+) exposures, loss ([\d.]+)$",
                                      log.read_text(), flags=re.MULTILINE)
            if measurements:
                update, exposures, loss = measurements[-1]
                sections.insert(1, ("Latest recorded update", table(
                    ("CUDA run", "Updates", "Exposures", "Latest batch loss"),
                    [(record["stage"], update, exposures, loss)],
                )))
    render(DASHBOARD / "index.html", "Context-aware translation", note, sections)


def confirm_scores(review):
    return [
        (metric, result["requests"], result["correct"]["expanded"], result["correct"]["candidate"],
         f'{100 * result["candidate_delta"]:+.1f} percentage points',
         f'{100 * result["cluster_bootstrap_interval"][0]:+.1f} to {100 * result["cluster_bootstrap_interval"][1]:+.1f}')
        for metric, result in review["results"].items()
    ]


def finalize(runs, window, summary_path):
    start, end = (datetime.fromisoformat(window[key]) for key in ("start", "end"))
    now = datetime.now(timezone.utc)
    elapsed = (end - start).total_seconds()
    if now < end or elapsed != 18000:
        raise ValueError("The full five-hour window has not elapsed")
    decision = read_json(SESSION / "decision.json")
    chosen = decision["confirmed_run"]
    if chosen not in runs or "real-confirmation" not in runs[chosen]["results"]:
        raise ValueError("Missing the frozen original-text confirmation")
    for name, field in (("source", "path"), ("context", "dataset")):
        manifest = read_json(TASK / f"datasets/checkdata/teacher-translation-5h-{name}.manifest.json")
        path = manifest[field]
        if runs[chosen]["inputs"].get(path) != manifest["sha256"] or digest(ROOT / path) != manifest["sha256"]:
            raise ValueError(f"Changed or missing frozen {name} panel")
    review_path = SESSION / f"{chosen}-blind-scores.json"
    review = read_json(review_path)
    if review["panel"] != "real-confirmation" or review["predictions_sha256"] != digest(
        SESSION / f"{chosen}-outputs.json"
    ):
        raise ValueError("The review must refer to the frozen confirmation predictions")
    if review["results"]["meaning"]["requests"] != 81:
        raise ValueError("Incomplete frozen original-text review")
    prep = prepare(TASK)
    out = TASK / "experiments/evaluations" / f"{IDENTIFIER}.json"
    rel = out.relative_to(ROOT).as_posix()
    record = {
        "id": IDENTIFIER, "window": window, "recorded_at": now.isoformat(), "elapsed_seconds": elapsed,
        "stages": runs, "decision": decision, "confirmation_review": review,
        "summary_sha256": digest(summary_path),
        "cuda_run_seconds": round(sum(run["seconds"] for run in runs.values()), 2),
        "training_exposures": sum(run["training"]["exposures"] for run in runs.values() if run.get("training")),
        "source_fingerprints": read_json(SESSION / "source-fingerprints.json"),
    }
    write_json(out, record)

    confirmation = table(("Teacher criterion", "Requests", "Previous reference", "Challenger",
                          "Change", "95% group bootstrap, points"), confirm_scores(review))
    directions = [
        (criterion, direction, row["requests"], row["correct"]["expanded"], row["correct"]["candidate"])
        for criterion, result in review["results"].items()
        for direction, row in result["directions"].items()
    ]
    render(DASHBOARD / f"{IDENTIFIER}.html", "Five-hour translation Teacher session",
           "Paired confirmation on frozen original supplier text in Dutch, French, English and German.", [
               ("Frozen original-text confirmation", confirmation),
               ("Results by language direction", table(("Criterion", "Direction", "Requests", "Previous reference",
                                                         "Challenger"), directions)),
               *view_sections(runs),
               ("Teacher assessment", "<pre style='white-space:pre-wrap'>" + escape(summary_path.read_text()) + "</pre>"),
           ])
    render(DASHBOARD / "index.html", "Context-aware translation", "Five-hour CUDA session completed.", [
        ("Latest session", f'<a href="{IDENTIFIER}.html">Five-hour CUDA training and confirmation</a>'),
        ("Frozen original-text confirmation", confirmation),
        ("Previous session", '<a href="teacher-translation-full30-20261202.html">Full half-hour CUDA session</a>'),
    ])

    state = prep["state"]
    state["sessions"] = [entry for entry in state["sessions"] if entry["id"] != IDENTIFIER]
    state["sessions"].append({"id": IDENTIFIER, "status": "completed", "record": rel})
    state["experiments"] = [entry for entry in state["experiments"] if entry["receipt"] != rel]
    state["experiments"].extend({"stage": name, "receipt": rel} for name in runs)
    state["evaluations"] = [entry for entry in state["evaluations"] if entry != rel] + [rel]
    state["checkpoints"] = [entry for entry in state["checkpoints"] if f"/{IDENTIFIER}/" not in entry["checkpoint"]]
    state["checkpoints"].extend(run["training"] for run in runs.values() if run.get("training"))
    if decision.get("general_checkpoint"):
        state["best_experimental_checkpoint"] = decision["general_checkpoint"]
        state["best_experimental_prompt"] = decision.get("general_prompt", "plain")
    state["next_steps"] = decision["next_steps"]
    for key in ("input_fingerprints", "reference_fingerprints", "dataset_manifest_fingerprints"):
        state[key] = prep[key]
    write_state(TASK / "TASK_STATE.json", state)
    print(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--live")
    modes.add_argument("--final", type=Path)
    args = parser.parse_args()
    window, runs = read_json(SESSION / "window.json"), completed_runs()
    if args.final:
        finalize(runs, window, args.final)
    else:
        progress(runs, args.live, window)


if __name__ == "__main__":
    main()
