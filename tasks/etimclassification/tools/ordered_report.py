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
    for name in ("class_confirmation", "feature_class_confirmation", "feature_confirmation",
                 "breadth_confirmation", "language_confirmation", "retrieval_confirmation",
                 "metric_bolt_confirmation", "hrv_development", "hrv_confirmation", "hrv_robustness",
                 "hrv_legacy_features", "hrv_masked_wattage"):
        if source := review.get(name):
            report = read_json(ARTIFACTS / f"{source}.json")
            result = {}
            for panel, data in report["panels"].items():
                result[panel] = {k: v for k, v in data.items() if k not in {"rows", "arms", "scores"}}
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
        "started_at": review["start_utc"], "experimental_deadline": review["deadline_utc"],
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
    project = index["tasks"]["etimclassification"]
    project["latest_session"] = session
    for candidate_path in review.get("candidates", []):
        pointer = read_json(TASK / candidate_path)
        release = pointer["release_id"]
        state.setdefault("experimental_candidates", {})[release] = {
            "pointer": candidate_path, "evaluation": evaluation, "manifest_sha256": pointer["manifest_sha256"],
        }
        project["latest_experimental_candidate"] = release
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
    rank_training, feature_training, retrieval_training = {}, {}, {}
    for run in runs:
        path = ARTIFACTS / run["id"] / "metrics.json"
        if not path.is_file():
            continue
        if "tools.ordered_margin" in run["command"]:
            rank_training[run["id"]] = read_json(path)
        if "tools.embedding_session" in run["command"]:
            retrieval_training[run["id"]] = read_json(path)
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
    profile = None
    if profile_run := review.get("hrv_profile"):
        profile = read_json(ARTIFACTS / f"{profile_run}.json")
        folds = profile["leave_family_out"][str(profile["regularization"])]
        sections.append(("Operating measurement training", table(
            ("Held training series", "Exact share"), [(family, f"{score:.1%}") for family, score in folds.items()])))
    missing_wattage = None
    if missing_run := review.get("hrv_missing_wattage"):
        missing_wattage = read_json(ARTIFACTS / f"{missing_run}.json")
        comparisons = [(panel, evidence.replace("_", " "), counts["cases"], counts["current"], counts["reduced_profile"])
                       for panel, splits in missing_wattage["comparison"].items()
                       for evidence, counts in splits.items()]
        sections.append(("Exploratory model without fan wattage", table(
            ("Panel", "Source fields", "Cases", "Installed class policy", "Reduced profile"), comparisons)))
    if sources := review.get("native_input_coverage"):
        sections.append(("New native product coverage", table(
            ("Source", "Layout", "Languages", "Product identifiers", "Groups", "Verified GTINs"),
            [(item["source"], item["format"], ", ".join(item["languages"]), item["ids"],
              item["groups"], item.get("with_gtin", 0)) for item in sources])))
    if checks := review.get("input_coverage_sample"):
        sections.append(("Matched input sample", table(
            ("Reader", "Files", "Readable product files", "IDs", "Records with evidence"),
            [(name, values["files"], values["sampled"], values["records_with_id"], values["records_with_evidence"])
             for name, values in checks.items()])))
    if live := review.get("live_workbook_validation"):
        sections.append(("Workbook results through the installed search", table(
            ("Candidate and input reader", "Products", "Exact classes", "Matched features", "Audited features", "Valid"),
            [(name, arm["cases"], arm["correct"], arm.get("matched_features", 0),
              arm["expected_features"], arm["valid"]) for name, arm in live.items()])))
    for title, evaluation in measures.items():
        classes, feature_values, releases = class_results(evaluation)
        sections.append((title.replace("_", " ").capitalize(), table(
            ("Panel", "Arm", "Families", "Exact classes", "Cases", "Valid", "Abstained", "Pairs per minute"), classes)))
        if releases:
            sections.append(("Exact classes by release", table(("Panel", "Arm", "ETIM release", "Exact", "Cases"), releases)))
        exact_by_class = [(panel, arm, code, item["correct_by_class"].get(code, 0), cases)
                          for panel, data in evaluation["panels"].items()
                          for arm, item in data["arms"].items()
                          for code, cases in sorted(item.get("cases_by_class", {}).items())]
        if exact_by_class:
            sections.append(("Exact decisions by ETIM class", table(
                ("Panel", "Arm", "Expected class", "Exact", "Cases"), exact_by_class)))
        if feature_values:
            sections.append(("Typed feature matches", table(
                ("Panel", "Arm", "Matched", "Expected", "Emitted on reviewed codes", "Expected on correct classes"),
                feature_values)))
        timings = [(panel, arm, round(seconds / data["cases"], 3))
                   for panel, data in evaluation["panels"].items()
                   for arm, seconds in data.get("runtime_seconds", {}).items()]
        if timings:
            sections.append(("Warm inference latency", table(("Panel", "Arm", "Seconds per view"), timings)))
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
        source_strata = [(panel, arm, source, values["exact"], values["cases"])
                         for panel, data in evaluation["panels"].items() for arm, item in data["arms"].items()
                         for source, values in item.get("by_source", {}).items()]
        if source_strata:
            sections.append(("Exact classes by source", table(
                ("Panel", "Arm", "Source", "Exact", "Cases"), source_strata)))
        language_strata = []
        pairs = []
        for panel, data in evaluation["panels"].items():
            for arm, item in data["arms"].items():
                if counts := item.get("language_pairs"):
                    pairs.append((panel, arm, counts["pairs"], counts["both_exact"],
                                  counts["one_exact"], counts["same_decision"]))
                    language_strata.extend((panel, arm, locale, values["exact"], values["cases"])
                                           for locale, values in item.get("by_locale", {}).items())
        if pairs:
            sections.append(("Paired French and Dutch products", table(
                ("Panel", "Arm", "Products", "Both exact", "One exact", "Same decision"), pairs)))
        if language_strata:
            sections.append(("Exact classes by language", table(
                ("Panel", "Arm", "Language", "Exact", "Cases"), language_strata)))
    if rank_training:
        sections.append(("Groupwise ranking development", table(
            ("Experiment", "Checkpoint", "Training groups visited", "Correct first choices",
             "Validation groups", "Elapsed seconds"),
            [(experiment, step, row["unique_training_groups"], row["overall"]["correct"],
              row["overall"]["groups"], row["seconds"])
             for experiment, run in rank_training.items() for step, row in run["checkpoints"].items()])))
        sections.append(("Groupwise ranking by evidence source", table(
            ("Experiment", "Checkpoint", "Source", "Correct first choices", "Validation groups", "Visited groups"),
            [(experiment, step, source, metrics["correct"], metrics["groups"],
              row.get("visited_by_source", {}).get(source, "—"))
             for experiment, run in rank_training.items() for step, row in run["checkpoints"].items()
             for source, metrics in row["by_source"].items()])))
    if feature_training:
        sections.append(("Feature training development", table(
            ("Experiment", "Checkpoint", "Exact decisions", "Rows", "Correct values",
             "Supported values", "Values emitted"),
            [(experiment, step, row["correct"], row["cases"], row["true_positive"], row["eligible"], row["filled"])
             for experiment, checkpoints in feature_training.items() for step, row in checkpoints.items()])))
    if retrieval_training:
        sections.append(("Embedding retrieval development", table(
            ("Experiment", "Checkpoint", "Panel", "Cases", "Hybrid first 64", "Hybrid first 256"),
            [(experiment, step, panel, counts["cases"], counts["hybrid64"], counts["hybrid256"])
             for experiment, run in retrieval_training.items() for step, entry in run["checkpoints"].items()
             for panel, counts in entry.items() if isinstance(counts, dict) and "hybrid256" in counts])))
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
                               "retrieval_development": retrieval_training,
                               **({"operating_profile": profile} if profile else {}),
                               **({"missing_wattage_exploration": missing_wattage} if missing_wattage else {}),
                               "runs": [{k: r[k] for k in ("id","status","elapsed_seconds","method")} for r in runs]})
        persist(review, runs, checkpoints, destination.relative_to(TASK).as_posix(),
                evaluation.relative_to(TASK).as_posix())
        render(CURRENT / "index.html", "ETIM classification", subtitle,
               [*sections, ("Session reports", f"<p><a href='{session}.html'>Latest session</a> · "
                "<a href='etim-embedding-20261202.html'>Previous embedding session</a></p>")])


if __name__ == "__main__":
    main()
