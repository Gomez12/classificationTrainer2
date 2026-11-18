"""Persist a completed supplier-input session using only aggregate evidence."""

import argparse
from collections import Counter, defaultdict
from statistics import median

from dirty_trial import ROOT, TASK, payload_id, render_progress
from framework.methodology.state import digest, identifier, prepare, read_json, write_json
from framework.experiments.runner import now
from framework.datasets.registry import read_jsonl


def summarize_outputs(progress, path):
    sample = defaultdict(list)
    for row in read_jsonl(path) if path.is_file() else []:
        sample[row["result"]["Source"]["File"]].append(row)
    for name, stats in progress["files"].items():
        rows = sample[name]
        elapsed = sorted(row["seconds"] for row in rows)
        classified = [row for row in rows if row["result"]["Classification"][0]["Status"] == "classified"]
        both = [row for row in classified if row["lexical_status"] == "classified"]
        agree = sum(payload_id(row["result"]["Classification"][0]["EzBaseClassification"]) == row["lexical_leaf"]
                    for row in both)
        if len(rows) != sum(stats["semantic"].values()):
            if progress["status"] in {"completed", "sample_budget_exhausted"}:
                raise ValueError(f"Persisted classification output count is inconsistent for {name}")
            stats["semantic"] = dict(Counter(row["result"]["Classification"][0]["Status"] for row in rows))
            stats["lexical"] = dict(Counter(row["lexical_status"] for row in rows))
        stats.update(
            model_coverage=len(classified) / len(rows) if rows else None,
            both_classified=len(both), level4_agreement=agree,
            median_latency_seconds=median(elapsed) if elapsed else None,
            p95_latency_seconds=elapsed[(95 * len(elapsed) - 1) // 100] if elapsed else None,
        )
    return sum(len(rows) for rows in sample.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session")
    args = parser.parse_args()
    session = identifier(args.session)
    runs = TASK / "experiments/runs"
    run_path = runs / f"{session}.json"
    run = read_json(run_path)
    if run["status"] == "running":
        raise ValueError("The experiment must finish before the session is finalized")
    start = read_json(TASK / "experiments/sessions" / f"{session}-start.json")
    sources = read_json(TASK / "experiments/sessions" / f"{session}-sources.json")
    directory = ROOT / ".artifacts" / session
    report = TASK / f"deliverables/CurrentState/session-{session}.html"
    result = TASK / f"experiments/evaluations/{session}.json"
    progress = read_json(directory / "progress.json")
    if progress["status"] == "running":
        progress.update(status=run["status"], phase=f"Experiment ended with status {run['status']}",
                        elapsed_seconds=run["elapsed_seconds"], updated_at=run["finished_at"])
    sample_path = directory / "classified-records.jsonl"
    review_path = directory / "manual-review.json"
    if review_path.exists():
        review = read_json(review_path)
        progress.update(review=review["counts"], review_notes=review["method"])
    num_sampled = summarize_outputs(progress, sample_path)
    total = sum(item["articles"] for item in progress["files"].values())
    identified = sum(item["identified"] for item in progress["files"].values())
    classified = sum(item["semantic"].get("classified", 0) for item in progress["files"].values())
    current = prepare(TASK)
    unchanged = start["input_fingerprints"] == current["input_fingerprints"]
    progress.update(
        sample_records=num_sampled,
        coverage=classified / num_sampled if num_sampled else None,
        source_workbook_hashes={tag: source["sha256"] for tag, source in sources["sources"].items()},
        input_unchanged_during_trial=unchanged,
        accuracy_established=False,
        release_decision="Experimental readers only. Production promotion requires verified representative labels.",
        runtime_artifact={"path": sample_path.relative_to(ROOT).as_posix(),
                          "sha256": digest(sample_path), "records": num_sampled} if sample_path.is_file() else None,
    )
    write_json(result, progress)
    render_progress(report, progress)
    run.update(
        outcome="measured" if progress["status"] in {"completed", "sample_budget_exhausted"} and unchanged
        else "incomplete",
        conclusion=f"Extracted {identified:,} article identifiers from {total:,} source articles. "
                   f"The model classified {classified} of {num_sampled} sampled articles.",
        result=result.relative_to(TASK).as_posix(),
        implementations=read_json(directory / "execute-checksums.json"),
    )
    write_json(run_path, run)
    state_path = TASK / "TASK_STATE.json"
    state = read_json(state_path)
    entry = {
        "id": session, "report": report.relative_to(TASK).as_posix(),
        "evaluation": result.relative_to(TASK).as_posix(), "experimental_seconds": run["elapsed_seconds"],
        "budget_seconds": run["budget_seconds"], "prepared_at": start["prepared_at"],
        "finished_at": now(),
    }
    state["sessions"] = [item for item in state["sessions"] if item["id"] != session] + [entry]
    if session not in state["experiments"]:
        state["experiments"].append(session)
    if entry["evaluation"] not in state["evaluations"]:
        state["evaluations"].append(entry["evaluation"])
    if unchanged:
        state["input_fingerprints"] = current["input_fingerprints"]
    obsolete = "No supplied DirtyInputData or GoldenInputData was available. Real input coverage and real-product accuracy are unverified."
    state["known_problems"] = [item for item in state["known_problems"] if item != obsolete]
    limitation = ("The dirty-input trial measured experimental ingestion and coverage. Representative real-product "
                  "accuracy remains unverified because there are no protected verified labels.")
    if limitation not in state["known_problems"]:
        state["known_problems"].insert(0, limitation)
    state["unfinished_work"] = [
        "Integrate the experimental supplier readers into a separate candidate and verify its standalone entry point.",
        "Measure accuracy, coverage and abstention on independently verified representative products.",
        "Promote an initial stable release after the task gates are satisfied.",
    ]
    state["next_steps"] = [
        "Review disputed classification paths using independently established product labels.",
        "Compare the next standalone candidate with the paired trial and preserve the current release.",
    ]
    write_json(state_path, state)
    print(run["conclusion"])


if __name__ == "__main__":
    main()
