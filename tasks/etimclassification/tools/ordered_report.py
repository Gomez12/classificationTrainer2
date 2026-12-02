"""Publish aggregate results of the ordered ETIM Teacher session."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from framework.methodology.state import ROOT, digest, prepare, read_json, task_path, write_json
from framework.reporting.html import bullets, render, table

TASK = task_path("etimclassification")
ARTIFACTS = TASK / ".artifacts"
EVALUATIONS = TASK / "experiments/evaluations"
CURRENT = TASK / "deliverables/CurrentState"


def class_results(data):
    rows, feature_values, releases = [], [], []
    for panel, record in data.get("panels", {}).items():
        for arm, item in record["arms"].items():
            runtime = item["runtime"]
            rows.append((panel, arm, record["families"], runtime["correct"], record["cases"],
                         runtime["valid"], runtime["abstained"], round(record["paired_cases_per_minute"], 1)))
            for name, values in item.get("by_version", {}).items():
                releases.append((panel, arm, name, values["exact"], values["cases"]))
            if feature := runtime.get("audited_features"):
                feature_values.append((panel, arm, feature["matched"], feature["expected"],
                                       feature["emitted"], feature["expected_given_correct_class"]))
    return rows, feature_values, releases


def observations(runs, review):
    checkpoints, measurements = [], {}
    for run in runs:
        stem = run["id"]
        folder = ARTIFACTS / stem
        for weights in sorted(folder.glob("step-*/adapter_model.safetensors")):
            checkpoints.append({"directory": weights.parent.relative_to(TASK).as_posix(), "sha256": digest(weights)})
    for name in ("class_confirmation", "feature_class_confirmation", "feature_confirmation", "breadth_confirmation"):
        if source := review.get(name):
            report = read_json(ARTIFACTS / f"{source}.json")
            result = {}
            for panel, data in report["panels"].items():
                result[panel] = {k: v for k, v in data.items() if k not in {"rows", "arms"}}
                result[panel]["arms"] = {
                    arm: {k: v for k, v in item.items()
                          if k not in {"rows", "outcomes", "gaps", "predictions", "known_class_details"}}
                    for arm, item in data["arms"].items()}
            measurements[name] = {"complete": report["complete"], "panels": result}
    return checkpoints, measurements


def persist(review, runs, checkpoints, relative_report, evaluation):
    session = review["session"]
    found = prepare(TASK)
    state = found["state"]
    for key in ("input_fingerprints", "reference_fingerprints", "dataset_manifest_fingerprints"):
        state[key] = found[key]
    state["experiments"] = list(dict.fromkeys([*state["experiments"], *(
        f'experiments/runs/{item["id"]}.json' for item in runs)]))
    state["checkpoints"] = list(dict.fromkeys([*state["checkpoints"], *(x["directory"] for x in checkpoints)]))
    state["evaluations"] = list(dict.fromkeys([*state["evaluations"], evaluation]))
    state["sessions"] = [entry for entry in state["sessions"] if entry["id"] != session]
    state["sessions"].append({
        "id": session, "budget_seconds": review["authorized_seconds"],
        "experimental_seconds": sum(run["elapsed_seconds"] for run in runs),
        "report": relative_report, "evaluation": evaluation, "decision": review["decision"],
        "completed_at": datetime.now(timezone.utc).isoformat(),
    })
    if paths := review.get("dataset_manifests"):
        state["datasets"][session] = {"manifests": paths}
    if priorities := review.get("next_steps"):
        state["next_steps"] = priorities
    if problems := review.get("limitations"):
        state["known_problems"] = list(dict.fromkeys([*state["known_problems"], *problems]))
    root_index = ROOT / "PROJECT_INDEX.json"
    index = read_json(root_index)
    index["tasks"]["etimclassification"]["latest_session"] = session
    path = TASK / "TASK_STATE.json"
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(state, ensure_ascii=True, indent=2) + "\n")
    pending.replace(path)
    write_json(root_index, index)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("review", type=Path)
    parser.add_argument("--final", action="store_true")
    args = parser.parse_args()
    review = read_json(args.review)
    session = review["session"]
    runs = [read_json(path) for path in sorted((TASK / "experiments/runs").glob(f"{session}-*.json"))]
    checkpoints, measures = observations(runs, review)
    rank_training, feature_training = {}, {}
    for run in runs:
        path = ARTIFACTS / run["id"] / "metrics.json"
        if not path.is_file():
            continue
        if "tools.ordered_margin" in run["command"]:
            rank_training[run["id"]] = read_json(path)
        if "tools.fit_etim" in run["command"] and run["id"].startswith(f"{session}-2"):
            feature_training[run["id"]] = {
                step: entry["metrics"]["feature"]
                for step, entry in read_json(path).get("extra_evaluations", {}).items()
                if "feature" in entry["metrics"]
            }
    baseline = review["baseline"]
    phase = review["phase"]
    subtitle = f"{phase} · Reference {baseline} · Deadline {review['deadline_utc']}"
    sections = []
    if review.get("decision"):
        sections.append(("Decision", bullets([review["decision"]])))
    for title, evaluation in measures.items():
        classes, feature_values, releases = class_results(evaluation)
        sections.append((title.replace("_", " ").capitalize(), table(
            ("Panel", "Arm", "Families", "Exact classes", "Cases", "Valid", "Abstained", "Pairs per minute"), classes)))
        sections.append(("Exact classes by release", table(("Panel", "Arm", "ETIM release", "Exact", "Cases"), releases)))
        if feature_values:
            sections.append(("Typed feature matches", table(
                ("Panel", "Arm", "Matched", "Expected", "Emitted on reviewed codes", "Expected on correct classes"),
                feature_values)))
        oracle, unsupported, release_features = [], [], []
        for panel, data in evaluation["panels"].items():
            for arm, item in data["arms"].items():
                for kind, value in item.get("known_class_by_type", {}).items():
                    oracle.append((panel, arm, kind, *(value.get(key, 0) for key in
                                  ("expected", "offered", "matched", "wrong_value", "unreviewed_emissions"))))
                known = item.get("known_class", {})
                if "unsupported_checked" in known:
                    actual = item["runtime"]["audited_features"]
                    unsupported.append((panel, arm, known["unsupported_checked"], known["unsupported_emissions"],
                                        actual["unsupported_emissions"]))
                for release, values in sorted(item.get("feature_by_release", {}).items()):
                    actual, given = values["runtime"], values["known_class"]
                    release_features.append((panel, arm, release, actual["expected"], actual["matched"],
                                             given["matched"], given["emitted"]))
        if oracle:
            sections.append(("Feature outcomes with verified class supplied", table(
                ("Panel", "Arm", "Type", "Expected", "Offered", "Matched", "Wrong value",
                 "Emissions outside audit"), oracle)))
        if unsupported:
            sections.append(("Unsupported field controls", table(
                ("Panel", "Arm", "Test fields", "Known-class emissions", "End-to-end emissions"), unsupported)))
        if release_features:
            sections.append(("Feature values by ETIM release", table(
                ("Panel", "Arm", "ETIM release", "Expected", "End-to-end matched",
                 "Known-class matched", "Known-class emitted"), release_features)))
    if rank_training:
        sections.append(("Groupwise ranking development", table(
            ("Checkpoint", "Training groups visited", "Correct first choices", "Validation groups",
             "Native first choices", "Native validation groups", "Elapsed seconds"),
            [(step, row["unique_training_groups"], row["overall"]["correct"], row["overall"]["groups"],
              row["by_source"].get("Teacher-labelled DirtyInput product", {}).get("correct", "—"),
              row["by_source"].get("Teacher-labelled DirtyInput product", {}).get("groups", "—"),
              row["seconds"])
             for run in rank_training.values() for step, row in run["checkpoints"].items()])))
    if feature_training:
        sections.append(("Feature training development", table(
            ("Experiment", "Checkpoint", "Exact decisions", "Rows", "Correct values",
             "Supported values", "Values emitted"),
            [(experiment, step, row["correct"], row["cases"], row["true_positive"], row["eligible"], row["filled"])
             for experiment, checkpoints in feature_training.items() for step, row in checkpoints.items()])))
    sections.extend([
        ("Teacher reviews", bullets(review["reviews"])),
        ("Limitations", bullets(review.get("limitations", []))),
        ("Recorded runs", table(("Experiment", "Status", "Seconds", "Method"),
            [(r["id"], r["status"], r["elapsed_seconds"], r["method"]) for r in runs])),
    ])
    destination = CURRENT / (session + ".html")
    render(destination, "ETIM Teacher session", subtitle, sections)
    if args.final:
        evaluation = EVALUATIONS / (session + ".json")
        write_json(evaluation, {**review, "measurements": measures, "checkpoints": checkpoints,
                               "groupwise_development": rank_training, "feature_development": feature_training,
                               "runs": [{k: r[k] for k in ("id","status","elapsed_seconds","method")} for r in runs]})
        persist(review, runs, checkpoints, destination.relative_to(TASK).as_posix(),
                evaluation.relative_to(TASK).as_posix())
        render(CURRENT / "index.html", "ETIM classification", subtitle,
               [*sections, ("Session reports", f"<p><a href='{session}.html'>Latest session</a> · "
                "<a href='etim-embedding-20261202.html'>Previous embedding session</a></p>")])


if __name__ == "__main__":
    main()
