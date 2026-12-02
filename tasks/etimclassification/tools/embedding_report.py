"""Write an ETIM embedding Teacher report using aggregate results only."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path

from framework.methodology.state import ROOT, digest, prepare, read_json, task_path, write_json
from framework.reporting.html import bullets, chart, render, table

SESSION = "etim-embedding-20261202"
TASK = task_path("etimclassification")
ARTIFACTS = TASK / ".artifacts"
REPORT = f"deliverables/CurrentState/{SESSION}.html"
EVALUATION = f"experiments/evaluations/{SESSION}.json"
MANIFEST = "datasets/checkdata/goldensynthetic/embedding-confirmation-v1.manifest.json"


def dataset_scope():
    panels = {}
    for suffix in ("authored", "reviewed", "provisional", "audit-draw", "dimension-reviewed"):
        path = ARTIFACTS / f"{SESSION}-{suffix}.jsonl"
        if path.exists():
            with path.open() as stream:
                rows = [json.loads(line) for line in stream]
            panels[suffix] = {
                "sha256": digest(path), "cases": len(rows),
                "groups": len({row["group_id"] for row in rows}),
                "families": len({row["catalog_group"] for row in rows}),
                "versions": dict(Counter(row["version"] for row in rows)),
                "locales": dict(Counter(row["locale"] for row in rows)),
                "expected_features": sum(len(row.get("features_expected", {})) for row in rows),
            }
    return panels


def paired_result(path, examples):
    content = read_json(path)
    result = {}
    for panel, details in content["panels"].items():
        arms = details["arms"]
        a, b = arms["incumbent"], arms["challenger"]
        changes = Counter(gained=0, lost=0, both_correct=0, both_missed=0)
        for row, previous, current in zip(a["rows"], a["outcomes"], b["outcomes"], strict=True):
            expected = row["class_id"]
            before, after = previous["class_id"] == expected, current["class_id"] == expected
            key = {(False, True): "gained", (True, False): "lost",
                   (True, True): "both_correct", (False, False): "both_missed"}[before, after]
            changes[key] += 1
        result[panel] = {
            **{key: value for key, value in details.items() if key != "arms"},
            "paired_changes": dict(changes),
            "arms": {name: {key: value for key, value in arm.items() if key not in {"rows", "outcomes"}}
                     for name, arm in arms.items()},
        }
    return {"complete": content["complete"], "seconds": content["seconds"], "panels": result,
            "representative_errors": examples}


def observations(runs):
    experiments, checkpoints = {}, []
    for run in runs:
        name = run["id"]
        folder = ARTIFACTS / name
        training = folder / "metrics.json"
        results = ARTIFACTS / f"{name}.json"
        if training.is_file():
            report = read_json(training)
            if "extra_evaluations" in report:
                experiments[name] = {
                    key: {step: item["metrics"] for step, item in report[key].items()}
                    for key in ("evaluations", "extra_evaluations")
                }
            else:
                experiments[name] = report
        elif results.is_file():
            records = read_json(results)
            if "metrics" in records:
                experiments[name] = records["metrics"]
        for weights in sorted(folder.glob("step-*/adapter_model.safetensors")):
            checkpoints.append({"directory": weights.parent.relative_to(TASK).as_posix(),
                                "sha256": digest(weights)})
    return experiments, checkpoints


def followup_results(review):
    results = {}
    if name := review.get("chooser_run"):
        source = read_json(ARTIFACTS / f"{name}.json")
        source["panels"] = {
            panel: {**{key: value for key, value in item.items() if key not in {"rows", "arms"}},
                    "arms": {arm: {key: value for key, value in info.items() if key != "results"}
                             for arm, info in item["arms"].items()}}
            for panel, item in source["panels"].items()
        }
        results["chooser"] = source
    for key in ("feature_oracle", "dimension_transfer"):
        if name := review.get(key):
            source = read_json(ARTIFACTS / f"{name}.json")
            results[key] = {
                panel: {mode: {key: value for key, value in item.items() if key != "gaps"}
                        for mode, item in modes.items()}
                for panel, modes in source["panels"].items()
            }
    if name := review.get("dimension_curriculum"):
        results["dimension_curriculum"] = read_json(ARTIFACTS / f"{name}-summary.json")
    return results


def persist_state(runs, checkpoints, review):
    observed = prepare(TASK)
    state = observed["state"]
    for key in ("input_fingerprints", "reference_fingerprints", "dataset_manifest_fingerprints"):
        state[key] = observed[key]
    state["experiments"] = list(dict.fromkeys([*state["experiments"], *(
        f'experiments/runs/{run["id"]}.json' for run in runs)]))
    state["checkpoints"] = list(dict.fromkeys([*state["checkpoints"], *(
        checkpoint["directory"] for checkpoint in checkpoints)]))
    state["evaluations"] = list(dict.fromkeys([*state["evaluations"], EVALUATION]))
    state["datasets"][SESSION] = {"manifest": MANIFEST}
    state["next_steps"] = review["next_steps"]
    state["known_problems"] = list(dict.fromkeys([*state["known_problems"], *review.get("known_problems", [])]))
    state["sessions"] = [entry for entry in state["sessions"] if entry["id"] != SESSION]
    state["sessions"].append({
        "id": SESSION, "budget_seconds": 3600, "experimental_seconds": review["experimental_seconds"],
        "report": REPORT, "evaluation": EVALUATION, "decision": review["decision"],
        "completed_at": datetime.now(timezone.utc).isoformat(),
    })
    index_path = ROOT / "PROJECT_INDEX.json"
    index = read_json(index_path)
    index["tasks"]["etimclassification"]["latest_session"] = SESSION
    if candidate := review.get("candidate_pointer"):
        pointer = read_json(TASK / candidate)
        state["experimental_candidates"][pointer["release_id"]] = {
            "pointer": candidate, "evaluation": EVALUATION, "manifest_sha256": pointer["manifest_sha256"],
        }
        index["tasks"]["etimclassification"]["latest_experimental_candidate"] = pointer["release_id"]
    # Keep input fingerprints reversible for legacy filenames containing undecodable bytes.
    state_path = TASK / "TASK_STATE.json"
    pending = state_path.with_suffix(".tmp")
    pending.write_text(json.dumps(state, ensure_ascii=True, indent=2, allow_nan=False) + "\n")
    pending.replace(state_path)
    write_json(index_path, index)
    return state


def render_reports(data, state, live=False):
    development, paired, bars, features, strata, decisions, dimensions = [], [], [], [], [], [], []
    for run, measurements in data["development"].items():
        for checkpoint, observation in measurements.get("checkpoints", {}).items():
            for name, metrics in observation.items():
                if isinstance(metrics, dict) and "hybrid256" in metrics:
                    development.append((run.removeprefix(SESSION + "-"), checkpoint, name, metrics["cases"],
                                        metrics["dense16"], metrics["hybrid64"], metrics["hybrid256"]))
        for checkpoint, outcome in measurements.get("extra_evaluations", {}).items():
            if detail := outcome.get("feature"):
                dimensions.append((checkpoint, detail["eligible"], detail["true_positive"],
                                   detail["filled"], detail["abstained"]))
    for panel, detail in data["confirmation"].get("panels", {}).items():
        changes = detail["paired_changes"]
        for arm, measure in detail["arms"].items():
            runtime, retr = measure["runtime"], measure["retrieval"]
            paired.append((panel, arm, f'{runtime["correct"]}/{runtime["cases"]}', retr["hybrid64"],
                           retr["hybrid256"], runtime["abstained"], runtime["valid"]))
            bars.append((f"{panel} · {arm}", runtime["group_weighted_accuracy"], runtime["cases"]))
            if "decision_menu_offered" in runtime:
                decisions.append((panel, arm, runtime["wide_misses"], runtime["pruned_before_decision"],
                                  runtime["wrong_after_offered"], runtime["correct"]))
            for release, counts in measure["by_version"].items():
                strata.append((panel, arm, release, f'{counts["exact"]}/{counts["cases"]}', counts["offered"]))
            if audited := runtime.get("audited_features"):
                features.append((panel, arm, f'{audited["matched"]}/{audited["expected"]}',
                                 f'{audited["matched"]}/{audited["expected_given_correct_class"]}',
                                 f'{audited["matched"]}/{audited["emitted"]}'))
        paired.append((panel, "Paired changes", f'+{changes["gained"]} / −{changes["lost"]}',
                       "", "", "", f'{detail["paired_cases_per_minute"]:.1f} paired cases/min'))
    screens = [(name, panel, item["arms"]["incumbent"]["runtime"]["correct"],
                item["arms"]["challenger"]["runtime"]["correct"], item["cases"],
                round(item["paired_cases_per_minute"], 1))
               for name, report in data["development_runtime"].items()
               for panel, item in report["panels"].items()]
    followups = data["followups"]
    selector = [(name, item["cases"], item["arms"]["incumbent"]["correct"],
                 item["arms"]["trained_chooser"]["correct"])
                for name, item in followups.get("chooser", {}).get("panels", {}).items()]
    feature_oracle = [(panel, mode, results["counts"]["expected"], results["counts"]["offered"],
                       results["counts"]["matched"], results["counts"]["valid"])
                      for panel, modes in followups.get("feature_oracle", {}).items()
                      for mode, results in modes.items()]
    dimension_transfer = [(panel, mode, item["counts"]["expected"], item["counts"]["offered"],
                           item["counts"]["matched"], item["counts"]["emitted"], item["counts"]["extra"])
                          for panel, modes in followups.get("dimension_transfer", {}).items()
                          for mode, item in modes.items()]
    sections = [
        ("Release decision", bullets([data["decision"], *data.get("limitations", [])])),
        ("Versioned retrieval during training", table(
            ("Run", "Checkpoint", "Panel", "Cases", "Dense top 16", "Hybrid top 64", "Hybrid top 256"),
            development)),
        ("Development WebTest screening", table(
            ("Run", "Panel", "Incumbent exact", "Challenger exact", "Cases", "Paired cases per minute"), screens)),
        ("Paired WebTest results", chart(bars) + table(
            ("Panel", "Arm", "Exact", "Top 64", "Top 256", "Abstained", "Valid / throughput"), paired)),
        ("Failure location in the class pipeline", table(
            ("Panel", "Arm", "Absent from 256", "Removed before chooser", "Offered but missed", "Exact"),
            decisions)),
        ("Exact class by ETIM release", table(("Panel", "Arm", "Release", "Exact", "Offered at 256"), strata)),
        ("Reviewed feature values", table(
            ("Panel", "Arm", "Matches / expected", "Matches / expected on correct class",
             "Matches / emitted on reviewed codes"), features)),
        ("Feature diagnostic with the verified class supplied", table(
            ("Panel", "Policy", "Expected", "Offered", "Matched", "Valid records"), feature_oracle)),
        ("German chooser correction on development", table(
            ("Panel", "Cases", "Existing decision", "Trained correction"), selector)),
        ("Ordered dimensions on independent development groups", table(
            ("Checkpoint", "Eligible values", "Matches", "Filled", "Abstained"), dimensions)),
        ("Dimension specialist on supplier data with known classes", table(
            ("Panel", "Adapter", "Expected", "Offered", "Matched", "Emitted on audited codes",
             "Other outputs"), dimension_transfer)),
        ("Holdout coverage", table(("Panel", "Independent groups", "Families", "Languages",
                                    "ETIM releases", "Expected values"), [
            (name, v["groups"], v["families"], ", ".join(v["locales"]), ", ".join(v["versions"]),
             v["expected_features"]) for name, v in data["datasets"].items()])),
        ("Teacher reviews", bullets(data.get("reviews", []))),
        ("Representative errors", bullets(data["confirmation"].get("representative_errors", []))),
        ("Run records", table(("Run", "Status", "Wall seconds"),
                              [(run["id"].removeprefix(SESSION + "-"), run["status"],
                                run["elapsed_seconds"]) for run in data["runs"]])),
        ("Next steps", bullets(data.get("next_steps", []))),
    ]
    subtitle = f'Default candidate {state["candidate"]} · {SESSION}'
    if not live:
        render(TASK / REPORT, "ETIM embedding Teacher session", subtitle, sections)
    links = ("<p><a href='etim-rank-20261202.html'>Previous session</a>"
             if live else f"<p><a href='{SESSION}.html'>Latest session</a> · "
                          "<a href='etim-rank-20261202.html'>Previous session</a>")
    render(TASK / "deliverables/CurrentState/index.html", "ETIM classification", subtitle,
           [*sections, ("Session reports", links + "</p>")])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("review", type=Path)
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    review = read_json(args.review)
    runs = [read_json(path) for path in sorted((TASK / "experiments/runs").glob(f"{SESSION}-*.json"))]
    review["experimental_seconds"] = round(sum(run["elapsed_seconds"] for run in runs), 1)
    training, checkpoints = observations(runs)
    datasets = dataset_scope()
    confirmation = {}
    if run := review.get("confirmation_run"):
        confirmation = paired_result(ARTIFACTS / f"{run}.json", review.get("representative_errors", []))
    screening = {run.removeprefix(SESSION + "-"): paired_result(ARTIFACTS / f"{run}.json", [])
                 for run in review.get("development_runtime_runs", [])}
    data = {**review, "session": SESSION, "budget_seconds": 3600, "development": training,
            "development_runtime": screening, "checkpoints": checkpoints, "datasets": datasets,
            "confirmation": confirmation, "followups": followup_results(review), "runs": [
                {key: run[key] for key in ("id", "status", "elapsed_seconds")} for run in runs]}
    if args.live:
        state = read_json(TASK / "TASK_STATE.json")
    else:
        source = TASK / MANIFEST.replace(".manifest.json", ".tsv")
        write_json(TASK / MANIFEST, {"session": SESSION, "source": source.name, "sha256": digest(source),
                                    "panels": datasets, "supplier_rows": "Local artifacts only"})
        write_json(TASK / EVALUATION, data)
        state = persist_state(runs, checkpoints, review)
    render_reports(data, state, args.live)


if __name__ == "__main__":
    main()
