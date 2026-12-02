"""Publish aggregate ETIM Teacher session results and preserve previous session state."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from framework.methodology.state import ROOT, prepare, read_json, task_path, write_json
from framework.reporting.html import bullets, chart, render, table


SESSION = "etim-half-20261202"
TASK = task_path("etimclassification")
ARTIFACTS = TASK / ".artifacts"
REPORT = f"deliverables/CurrentState/{SESSION}.html"
DATASET = "datasets/checkdata/goldensynthetic/half-confirmation-v1.manifest.json"


def summary(config):
    path = ARTIFACTS / f'{config["id"]}.json'
    run = read_json(path)
    return {"seconds": run["seconds"], "paired_cases_per_minute": run["paired_cases_per_minute"],
            "metrics": run["metrics"]}


def confirmation_data(raw, config, catalogs):
    data = {}
    errors = []
    for name, panel in raw["panels"].items():
        arms = {arm: {key: value for key, value in outcome.items() if key != "results"}
                for arm, outcome in panel["arms"].items()}
        rows = panel["rows"]
        for arm, outcome in arms.items():
            if arm == "baseline":
                continue
            changes = {"gains": 0, "losses": 0, "shared_hits": 0, "shared_misses": 0}
            for row in rows:
                base = row["predictions"]["baseline"] == row["class_id"]
                new = row["predictions"][arm] == row["class_id"]
                changes[{(False, True): "gains", (True, False): "losses",
                         (True, True): "shared_hits", (False, False): "shared_misses"}[base, new]] += 1
            outcome["paired_changes"] = changes
        data[name] = {"cases": panel["cases"], "seconds": panel["seconds"],
                      "paired_cases_per_minute": panel["paired_cases_per_minute"], "arms": arms}
        if not any(spec["name"] == name and spec.get("features") for spec in config["panels"]):
            continue
        challenger = next(arm for arm in arms if arm != "baseline")
        failed = [row for row in rows if row["predictions"][challenger] != row["class_id"]]
        for row in failed[:5]:
            classes = catalogs[row["version"]]["Class"]
            captions = []
            for code in (row["class_id"], row["predictions"]["baseline"], row["predictions"][challenger]):
                captions.append(classes[code]["labels"].get("EN") or code if code else "Abstained")
            errors.append((name, row["version"], *captions,
                           "Yes" if row["class_id"] in row["menus"][challenger] else "No"))
    return data, errors


def append_unique(current, more):
    return list(dict.fromkeys([*current, *more]))


def update_state(runs, evaluation, checkpoint_paths, confirmation, duration, decision, next_steps):
    current = prepare(TASK)
    state = current["state"]
    for key in ("input_fingerprints", "reference_fingerprints", "dataset_manifest_fingerprints"):
        state[key] = current[key]
    state["experiments"] = append_unique(state["experiments"], (
        f'experiments/runs/{run["id"]}.json' for run in runs
    ))
    state["evaluations"] = append_unique(state["evaluations"], [evaluation])
    state["checkpoints"] = append_unique(state["checkpoints"], checkpoint_paths)
    state["datasets"][SESSION] = {"manifest": DATASET}
    state["next_steps"] = next_steps
    state["known_problems"] = append_unique(state["known_problems"], [
        "Local official ETIM catalogs contain no German class captions; generated synonyms are provisional.",
        "Real ETIM 11.0 evidence is still absent from the newly frozen supplier panels.",
    ])
    state["sessions"] = [item for item in state["sessions"] if item["id"] != SESSION]
    state["sessions"].append({"id": SESSION, "budget_seconds": 1800, "experimental_seconds": duration,
                              "report": REPORT, "evaluation": evaluation, "decision": decision,
                              "confirmation_complete": confirmation, "completed_at": datetime.now(timezone.utc).isoformat()})
    path = TASK / "TASK_STATE.json"
    # Input inventories can include an undecodable filename. Preserve it via JSON escaping.
    scratch = path.with_suffix(".tmp")
    scratch.write_text(json.dumps(state, ensure_ascii=True, indent=2) + "\n")
    scratch.replace(path)
    index_path = ROOT / "PROJECT_INDEX.json"
    index = read_json(index_path)
    index["tasks"]["etimclassification"]["latest_session"] = SESSION
    write_json(index_path, index)
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("confirmation_config", type=Path)
    parser.add_argument("decision_file", type=Path)
    args = parser.parse_args()
    decision = read_json(args.decision_file)
    config = read_json(args.confirmation_config)
    raw = read_json(ARTIFACTS / f'{config["id"]}.json')
    runs = [read_json(path) for path in sorted((TASK / "experiments/runs").glob(f"{SESSION}-*.json"))]
    elapsed = round(sum(run["elapsed_seconds"] for run in runs), 1)
    catalogs = read_json(ARTIFACTS / "catalogs.json")
    panels, errors = confirmation_data(raw, config, catalogs)
    scope = read_json(TASK / DATASET)["panels"]
    development = {}
    for run in runs:
        if run["status"] == "completed" and (
            run["command"][2:4] == ["-m", "tools.wide_calibration"]
            or (run["command"][2:4] == ["-m", "tools.retrieval_session"] and run.get("panel"))
        ):
            development[run["id"]] = summary(run)
    judges = [run["id"] for run in runs if run["command"][2:4] == ["-m", "tools.fit_etim"]]
    judge_metrics = {}
    for name in judges:
        path = ARTIFACTS / name / "metrics.json"
        if not path.exists():
            continue
        training = read_json(path)
        judge_metrics[name] = {
            step: {"supplier_exact": block["metrics"]["class"]["true_positive"],
                   "supplier_total": block["metrics"]["class"]["cases"],
                   "supplier_offered": block["metrics"]["class"]["offered"],
                   "synthetic_exact": training["evaluations"].get(step, {}).get("metrics", {}).get("class", {}).get("correct"),
                   "peak_gpu_bytes": training["evaluations"].get(step, {}).get("peak_gpu_bytes")}
            for step, block in training["extra_evaluations"].items()
        }
    dense_name = f"{SESSION}-07b-german-retrieval-lora"
    dense_path = ARTIFACTS / dense_name / "metrics.json"
    dense_metrics = read_json(dense_path) if dense_path.exists() else {}
    checkpoint_paths = [
        f".artifacts/{name}/{path.name}"
        for name in [*judges, dense_name] for path in sorted((ARTIFACTS / name).glob("step-*"))
        if (path / "adapter_model.safetensors").exists()
    ]
    evaluation = f'experiments/evaluations/{config["id"]}.json'
    write_json(TASK / evaluation, {
        "session": SESSION, "complete": raw["complete"], "training_seconds_and_measurement": elapsed,
        "candidate": read_json(TASK / "deliverables/candidate.json")["release_id"],
        "policies": config["policies"], "panels": panels, "development": development,
        "checkpoints": config.get("checkpoints", {}), "search_seconds": raw.get("search_seconds"),
        "class_training": judge_metrics, "retrieval_training": dense_metrics,
        "decision": decision["summary"], "assessment": decision["assessment"],
    })
    state = update_state(runs, evaluation, checkpoint_paths, raw["complete"], elapsed,
                         decision["summary"], decision["next_steps"])
    quality, trend, feature_rows = [], [], []
    for name, panel in panels.items():
        for arm, outcome in panel["arms"].items():
            classes = outcome["class"]
            runtime = outcome.get("runtime")
            quality.append((name, arm, f'{classes["exact"]}/{classes["cases"]}',
                            f'{classes["group_exact"]:.1%}', classes["offered"], classes["abstained"],
                            f'{runtime.get("matched_features", 0)}/{runtime["expected_features"]}' if runtime else "Unscored",
                            f'{runtime["valid"]}/{classes["cases"]}' if runtime else "Unscored"))
            trend.append((f"{name} · {arm}", classes["group_exact"], classes["cases"]))
            if audited := outcome.get("audited_features"):
                feature_rows.append((name, arm, audited["matched"], audited["expected"], *(
                    f'{audited[key]:.1%}' if audited[key] is not None else "—"
                    for key in ("precision", "recall", "precision_given_correct_class", "recall_given_correct_class")
                )))
    dataset_rows = [(name, row["cases"], row["product_groups"], row["catalog_groups"],
                     row["expected_feature_values"], ", ".join(row["versions"]))
                    for name, row in scope.items()]
    sections = [
        ("Candidate", bullets([
            f'{state["candidate"]} · Task {state["task_version"]} · Framework {state["framework_version"]}',
            "LFM3-1.7B. ETIM 7.0 through 11.0. Compared class menus up to 256 with feature menus capped at 128.",
            decision["summary"],
        ])),
        ("Frozen results", chart(trend) + table(("Panel", "Policy", "Exact classes", "Group-weighted exact",
                                                "Target offered", "Abstained", "Reviewed feature values",
                                                "Catalog-valid outputs"), quality)),
        ("Audited feature values", table(("Panel", "Policy", "Matches", "Expected", "Precision", "Recall",
                                          "Precision given correct class", "Recall given correct class"), feature_rows)),
        ("Panel coverage", table(("Panel", "Products", "Product groups", "ETIM groups", "Reviewed features",
                                 "Versions"), dataset_rows) + bullets([
            "Inputs and official catalog snapshots were unchanged at the start of the session.",
            "Supplier labels are provisional. The manually reviewed product subset overlaps the frozen supplier panel.",
            "Independently authored synthetic confirmation spans four languages and five ETIM releases.",
            "The feature denominator contains documented expected values. Other emitted feature values were outside this review.",
        ])),
        ("Class LoRA development", table(("Run", "Checkpoint", "Exact supplier classes", "Target offered",
                                          "Exact synthetic classes", "Peak GPU GiB"),
            [(run, step, f'{block["supplier_exact"]}/{block["supplier_total"]}', block["supplier_offered"],
              block["synthetic_exact"] if block["synthetic_exact"] is not None else "—",
              f'{block["peak_gpu_bytes"]/2**30:.1f}' if block["peak_gpu_bytes"] else "—")
             for run, steps in judge_metrics.items() for step, block in steps.items()])),
        ("Retrieval LoRA development", table(("Checkpoint", "Dense top 16", "Dense top 64", "Hybrid top 64", "Peak GPU GiB"),
            [(name, block["dense_top_16"], block["dense_top_64"], block["hybrid_top_64"],
              f'{block["peak_gpu_bytes"]/2**30:.1f}') for name, block in dense_metrics.items()])),
        ("Representative class errors", table(("Panel", "ETIM", "Expected", "Current candidate", "Challenger",
                                               "Challenger offered target"), errors)),
        ("Confirmation throughput", table(("Panel", "Cases", "Paired cases per minute after retrieval"),
                                         [(name, block["cases"], f'{block["paired_cases_per_minute"]:.1f}')
                                          for name, block in panels.items()]) + bullets([
            f'Candidate menus prepared in {raw.get("search_seconds", 0):.1f} seconds across the confirmation panels.',
        ])),
        ("Experiment history", table(("Experiment", "Status", "Seconds", "Hypothesis"),
                                     [(run["id"], run["status"], run["elapsed_seconds"], run["hypothesis"]) for run in runs])),
        ("Assessment", bullets(decision["assessment"])),
        ("Open work", bullets(state["known_problems"] + state["next_steps"])),
    ]
    render(TASK / REPORT, "ETIM Teacher session", f"December 2, 2026 · {elapsed:.1f} experimental seconds", sections)
    render(TASK / "deliverables/CurrentState/index.html", "ETIM classification",
           f'Candidate {state["candidate"]} · Teacher session December 2, 2026',
           sections[:5] + [("Session reports", '<p><a href="etim-half-20261202.html">Latest session</a> · '
                                              '<a href="etim-hour-20261202.html">Earlier session</a></p>')])
    print(evaluation)


if __name__ == "__main__":
    main()
