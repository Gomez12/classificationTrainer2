"""Render the five-hour Teacher journal with the existing task dashboard."""

import argparse
from datetime import datetime, timezone
from pathlib import Path

from framework.methodology.state import ROOT, read_json, write_json
from teacher import render_session


def measured_scores(value, labels=()):
    if isinstance(value, dict):
        if "eligible" in value and ("exact" in value or "correct" in value):
            cohort, *parts = labels
            exact = value.get("exact", value.get("correct", 0))
            yield cohort, " · ".join(parts) or "measured", {
                **value, "correct": exact,
                "issued": value.get("issued", exact + value.get("wrong", 0)),
                "eligible_candidate": value.get("eligible_candidate", value.get("candidate_available", "—")),
            }
        else:
            for key, item in value.items():
                yield from measured_scores(item, (*labels, key))
    elif isinstance(value, list):
        for index, item in enumerate(value, 1):
            if isinstance(item, dict):
                setting = item.get("margins") or item.get("setting") or str(index)
                yield from measured_scores(item, (*labels, str(setting)))


def phase(review):
    elapsed = review.get("seconds")
    if elapsed is None and (rate := review.get("paired_cases_per_minute")):
        elapsed = round(60 * review.get("paired_cases", 0) / rate, 2)
    result = {
        "id": review["run"],
        "hypothesis": review.get("hypothesis", review.get("bottleneck", "")),
        "status": review["status"],
        "elapsed_seconds": elapsed if elapsed is not None else "—",
        "review": {"decision": review["decision"], "assessment": review.get("finding", ""),
                   "examples": review.get("examples", [])},
        "hill_metrics": {label.replace("_", " "): review[key] for key, label in (
            ("new_groups", "new evaluation groups"), ("new_families", "new catalog families"),
            ("paired_cases", "paired cases"), ("paired_cases_per_minute", "paired cases per minute"),
            ("cached_pairs_per_minute", "cached pairs per minute")) if key in review},
    }
    for key in ("dataset", "breadth_profile", "breadth_datasets", "ingestion_metrics"):
        if key in review:
            result[key] = review[key]
    if training := review.get("training"):
        result["training"] = training
    if scores := review.get("scores"):
        normalized = {}
        for cohort, setting, value in measured_scores(scores, (review["run"],)):
            normalized.setdefault(cohort, {})[setting] = value
        result["scores"] = normalized
    return result


def render(directory, archive=None):
    journal = read_json(directory / "progress.json")
    intake = read_json(directory / "intake.json")
    original, extra = {}, {}
    for name, row in intake["files"].items():
        filename = name.removeprefix("DirtyInputData/")
        (original if "ingestion_sample" in row else extra)[filename] = row
    model_config = journal.get("reference_config")
    reference_path = ROOT / model_config if model_config else directory / "07-large-training" / "fit-config.json"
    fit_cfg = read_json(reference_path)
    action = journal.get("active_run")
    current = None
    if action:
        run_directory = directory / action["id"]
        run_config = next((path for filename in ("fit-config.json", "config.json", "score-config.json")
                           if (path := run_directory / filename).is_file()), None)
        hypothesis = read_json(run_config).get("hypothesis", "") if run_config else ""
        current = {"id": action["id"], "hypothesis": hypothesis,
                   "status": action.get("status", "running")}
        if receipt := action.get("checkpoints"):
            if (path := ROOT / receipt).is_file():
                fit = read_json(path)
                current["hill_metrics"] = {"new training families": fit["independent_groups"]}
                current["training"] = {key: fit[key] for key in (
                    "updates", "examples", "independent_groups", "languages", "seconds", "peak_gpu_bytes")}
    model = fit_cfg["models"][0]
    started = datetime.fromisoformat(journal["started_at"])
    observed = (datetime.fromisoformat(journal["finished_at"]) if "finished_at" in journal
                else datetime.now(timezone.utc))
    runs = [phase(review) for review in journal["reviews"]]
    heading = journal["phase"]
    if current:
        heading = current["hypothesis"]
    elif journal["status"] != "completed" and runs:
        heading = runs[-1]["review"]["decision"]
    progress = {**journal, "session": journal["id"], "model": model,
                "wall_seconds": (observed - started).total_seconds(),
                "experimental_seconds": round(sum(run["elapsed_seconds"] for run in runs
                                                  if isinstance(run["elapsed_seconds"], (int, float))), 3),
                "source_profile": original, "additional_input_profiles": extra,
                "runs": runs, "current": current, "phase": heading,
                "environment": {"accelerator": journal.get("accelerator", "NVIDIA GeForce RTX 5090")}}
    # The dashboard launcher can read the same progress file on subsequent refreshes.
    write_json(directory / "progress.json", progress)
    if archive:
        write_json(archive, progress)
    render_session(progress)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--archive", type=Path)
    options = parser.parse_args()
    render(options.directory, options.archive)


if __name__ == "__main__":
    main()
