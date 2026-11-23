"""Record one Teacher decision and optionally seal the next bounded experiment."""

import argparse
from pathlib import Path

from framework.experiments.runner import now
from framework.methodology.state import digest, identifier, read_json, write_json
from long_trial import ROOT, TASK, page
from report import report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=identifier)
    parser.add_argument("selection", type=Path)
    parser.add_argument("--review-only", action="store_true")
    args = parser.parse_args()
    payload = read_json(args.selection)
    state_file = TASK / "TASK_STATE.json"
    state = read_json(state_file)
    active = state.get("active_session") or {}
    if active.get("id") != args.session:
        raise ValueError("The selected session must be active")

    progress_file = ROOT / ".artifacts" / args.session / "progress.json"
    progress = read_json(progress_file)
    number = payload["round"]
    if (progress.get("mode") != "teacher_review" or progress["status"] != "awaiting_teacher_review"
            or len(progress["rounds"]) != number - 1 or number < 2):
        raise ValueError("Complete the current bounded run before recording its review")
    previous = progress["rounds"][-1]
    if previous["round"] != number - 1:
        raise ValueError("The previous experiment number is inconsistent")

    configs = TASK / "experiments/configs"
    next_config = None
    if not args.review_only:
        baseline = read_json(configs / f"{args.session}-01.json")
        next_config = {key: baseline[key] for key in
                       ("session", "models", "catalog_version", "configuration_version", "synthetic", "audit")}
        next_config.update(id=f"{args.session}-{number:02}", round=number, python_hash_seed=0)
        spec = payload["spec"]
        conflicting = {key for key in spec.keys() & next_config.keys() if spec[key] != next_config[key]}
        if conflicting:
            raise ValueError(f"Run configuration conflicts with the frozen session fields: {sorted(conflicting)}")
        next_config.update(spec)
        if revision := active.get("task_definition_revision"):
            next_config["task_definition_revision"] = revision
        next_config["implementations"] = {}
        for name in ("tools/run_teacher_iteration.py", *payload["implementations"]):
            implementation = (TASK / name).resolve()
            if not implementation.is_relative_to(TASK):
                raise ValueError("Record experiment implementations inside the task")
            next_config["implementations"][name] = digest(implementation)
        target = configs / f"{args.session}-{number:02}.json"
        if target.exists() and read_json(target) != next_config:
            raise FileExistsError(target)

    if not previous.get("teacher_review"):
        review = payload["review"]
        assessment = review["assessment"]
        examples = review["examples"]
        experiment = review["next_experiment"]
        if not all(text.strip() for text in (review["decision"], assessment, experiment)) or not examples:
            raise ValueError("Record a decision, assessment, and representative examples")
        previous["decision"] = review["decision"]
        previous["teacher_review"] = {"reviewed_at": now(), "assessment": assessment, "examples": examples,
                                      "next_experiment": experiment}
    progress.update(phase=payload.get("review_phase", f"Teacher reviewed run {number - 1}"), updated_at=now())
    active["reviewed_runs"] = number - 1
    for key, location in payload.get("datasets", {}).items():
        dataset = (TASK / location).resolve()
        relative = dataset.relative_to(TASK / "datasets").as_posix()
        state["datasets"][key] = dataset.relative_to(TASK).as_posix()
        state["dataset_manifest_fingerprints"][relative] = digest(dataset)
    write_json(state_file, state)
    write_json(progress_file, progress)
    write_json(TASK / "experiments/evaluations" / f"{args.session}.json", progress)
    page(TASK / "deliverables/CurrentState" / f"session-{args.session}.html", progress)
    report()
    if next_config is not None:
        write_json(target, next_config)
        print(target.relative_to(ROOT))


if __name__ == "__main__":
    main()
