"""Persist session state and publish static, privacy-preserving ETIM reports."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path

from framework.methodology.state import ROOT, digest, prepare, read_json, task_path, write_json
from framework.reporting.html import bullets, chart, render, table


SESSION = "etim-hour-20261202"


def inputs_summary(sources):
    out = []
    for root in ("DirtyInputData", "GoldenInputData"):
        rows = [row for row in sources if row["source"].startswith(root + "/")]
        languages = Counter()
        for row in rows:
            languages.update(row["languages"])
        out.append((root, len(rows), sum(row["articles"] for row in rows),
                    sum(row["product_groups"] for row in rows), sum(row["annotated"] for row in rows),
                    ", ".join(f"{key or 'unknown'} ({value:,})" for key, value in languages.most_common())))
    return out


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("evaluation_config", type=Path)
    cli.add_argument("--development-run", required=True)
    cli.add_argument("--checkpoint", required=True)
    cli.add_argument("--ingestion-audit", type=Path, required=True)
    args = cli.parse_args()
    task = task_path("etimclassification")
    artifacts = ROOT / ".artifacts/etimclassification"
    config = read_json(args.evaluation_config)
    evaluation = read_json(artifacts / f'{config["id"]}.json')
    trained = read_json(artifacts / args.development_run / "metrics.json")
    development = trained["evaluations"][args.checkpoint]["metrics"]
    datasets = read_json(artifacts / "dataset-summary.json")
    profile = read_json(artifacts / "profile.json")
    audit = read_json(args.ingestion_audit)
    pointer = read_json(task / "deliverables/candidate.json")
    runs = [read_json(path) for path in sorted((task / "experiments/runs").glob("*.json"))]
    runs = [run for run in runs if run["session_id"] == SESSION]
    elapsed_seconds = round(sum(run["elapsed_seconds"] for run in runs), 1)
    comparisons = {name: {arm: measures["overall"] for arm, measures in pair.items()}
                   for name, pair in evaluation["panels"].items()}
    persisted = {"paired_cases": evaluation["cases"],
                 "paired_cases_per_minute": evaluation["paired_cases_per_minute"],
                 "inference_seconds": evaluation["seconds"], "panels": comparisons,
                 "by_release": {name: {arm: measures["by_release"] for arm, measures in pair.items()}
                                for name, pair in evaluation["panels"].items()}}
    score_path = task / "experiments/evaluations" / f'{config["id"]}.json'
    write_json(score_path, persisted)
    write_json(task / "datasets/checkdata/goldensynthetic/session-panels-v1.manifest.json", {
        "session": SESSION, "case_build": "tools.prepare_cases --protected-input",
        "source_catalogs": "references/catalog-sources.json", "splits": datasets["splits"],
        "protected_records": "Local only",
    })
    write_json(task / "experiments/evaluations" / f"{SESSION}-ingestion-summary.json", {
        "totals": audit["totals"], "layouts": audit["layouts"],
        "scan_snapshot": inputs_summary(profile),
    })
    state = read_json(task / "TASK_STATE.json")
    current = prepare(task)
    state.update(input_fingerprints=current["input_fingerprints"],
                 reference_fingerprints=current["reference_fingerprints"],
                 dataset_manifest_fingerprints=current["dataset_manifest_fingerprints"],
                 candidate=pointer["release_id"], experiments=[f'experiments/runs/{run["id"]}.json' for run in runs],
                 checkpoints=[config[key] for key in ("adapter", "dense_adapter", "feature_adapter") if config.get(key)],
                 evaluations=[score_path.relative_to(task).as_posix()],
                 datasets={"synthetic_and_protected_panels": datasets["splits"],
                           "judge_training": {"sha256": trained.get("train_sha256", config.get("judge_train_sha256"))}},
                 known_problems=[
                     "Held-out supplier classes and features span ETIM 7.0 through 10.0.",
                     "Supplier annotations remain provisional outside the independently reviewed subset.",
                     "Generic, scanned, and multi-layout PDF catalogs need additional item-boundary adapters.",
                     "Closed menus can omit a correct class and explicit measurement units can be absent from source evidence.",
                 ],
                 next_steps=[
                     "Review the remaining real-product class errors and expand verified ETIM 11.0 examples.",
                     "Broaden evidence-bound feature measurements on unrelated product groups and source formats.",
                 ],
                 sessions=[{"id": SESSION, "budget_seconds": 3600, "experimental_seconds": elapsed_seconds,
                            "report": f"deliverables/CurrentState/{SESSION}.html",
                            "completed_at": datetime.now(timezone.utc).isoformat()}])
    staged = task / ".TASK_STATE.json.tmp"
    staged.write_text(json.dumps(state, ensure_ascii=True, indent=2) + "\n")
    staged.replace(task / "TASK_STATE.json")
    index_file = ROOT / "PROJECT_INDEX.json"
    index = read_json(index_file)
    index["tasks"]["etimclassification"].update(status="experimental", latest_session=SESSION,
                                                candidate=pointer["release_id"],
                                                state="tasks/etimclassification/TASK_STATE.json")
    write_json(index_file, index)

    quality_rows = []
    for name, pair in comparisons.items():
        for arm, metrics in pair.items():
            quality_rows.append((name, arm, f'{metrics["correct"]}/{metrics["cases"]}',
                                 f'{metrics["group_weighted_accuracy"]:.1%}', metrics["abstained"],
                                 f'{metrics["matched_features"]}/{metrics["expected_features"]}',
                                 f'{metrics["valid"]}/{metrics["cases"]}'))
    training_scope = read_json(artifacts / "wide-mixed-summary.json")
    feature_scope = read_json(artifacts / "feature-binding-summary.json")
    before = read_json(artifacts / f"{SESSION}-18-calibrate-features.json")["thresholds"]["3.0"]
    after = read_json(artifacts / f"{SESSION}-21-calibrate-specialist.json")["thresholds"][str(config["feature_margin"])]
    matched_bars = [(f"{name} · {arm}", metrics["group_weighted_accuracy"], metrics["cases"])
                    for name, pair in comparisons.items() for arm, metrics in pair.items()]
    training_rows = [(name, measures["metrics"]["class"]["correct"],
                      measures["metrics"]["feature"]["correct"],
                      measures["metrics"]["overall:end_to_end_feature"]["correct"])
                     for name, measures in trained["evaluations"].items()]
    error_rows = []
    catalogs = read_json(artifacts / "catalogs.json")
    for panel in ("authored", "reviewed-real"):
        if panel not in evaluation["panels"]:
            continue
        sample = [json.loads(line) for line in (artifacts / (panel + ".jsonl")).open()
                  if json.loads(line)["kind"] == "class"]
        predictions = evaluation["panels"][panel]["adapter"]["results"]
        for expected, returned in zip(sample, predictions, strict=True):
            correct = expected["class_id"]
            actual = returned["class_id"]
            if correct == actual:
                continue
            classes = catalogs[expected["version"]]["Class"]
            expected_caption = classes[correct]["labels"].get("EN", correct)
            actual_caption = classes[actual]["labels"].get("EN", actual) if actual else "Abstained"
            error_rows.append((panel, expected["version"], expected_caption, actual_caption))
            if sum(row[0] == panel for row in error_rows) == 4:
                break
    sections = [
        ("Candidate", bullets([pointer["release_id"], "ETIM releases 7.0, 8.0, 9.0, 10.0, and 11.0",
                               "64 candidate classes and up to 128 values per feature",
                               "LFM3-1.7B with specialized class, retrieval, and feature LoRA adapters"])),
        ("Matched runtime results", chart(matched_bars)
         + table(("Panel", "Judge", "Exact classes", "Group-weighted exact", "Abstentions",
                  "Matched reviewed feature values", "Catalog-valid results"), quality_rows)),
        ("Representative class errors", table(("Panel", "Release", "Expected catalog class",
                                                "Returned catalog class"), error_rows)),
        ("Training development", table(("Checkpoint", "Exact classes", "Feature decisions",
                                        "End-to-end feature decisions"), training_rows)),
        ("Training data and feature checks", table(
            ("Measure", "Result"), [
                ("Multilingual judge continuation decisions", training_scope["base_cases"] + training_scope["augmented_cases"]),
                ("Independent synthetic training groups in the original wide split", datasets["splits"]["train"]["groups"]),
                ("New feature controls with unsupported values", feature_scope["added_unsupported_values"]),
                ("Development values matched by shared judge", f'{before["matched"]}/{before["target"]}'),
                ("Values emitted by shared judge", before["filled"]),
                ("Development values matched by specialist", f'{after["matched"]}/{after["target"]}'),
                ("Values emitted by specialist", after["filled"]),
            ])),
        ("Input profile", table(("Partition", "Files", "Parsed or sampled articles", "Per-file groups, summed",
                                 "ETIM-annotated articles", "Languages"), inputs_summary(profile))),
        ("Deterministic reader audit", table(("File format", "Files with sampled products", "Sampled products", "Unsupported or unreadable"),
            [(layout, count.get("sampled", 0), count.get("records_with_id", 0),
              count.get("unsupported_or_unreadable", 0)) for layout, count in sorted(audit["layouts"].items())])),
        ("Run history", table(("Experiment", "Status", "Seconds", "Hypothesis"),
                              [(run["id"], run["status"], run["elapsed_seconds"], run["hypothesis"]) for run in runs])),
        ("Confirmation scope", bullets([
            f'{evaluation["cases"]} paired product cases at {evaluation["paired_cases_per_minute"]:.1f} paired products per minute.',
            "The authored panel has independently specified synthetic products and features.",
            "The reviewed real panel has manually reviewed classes and document-supported feature values.",
            "The larger supplier panel measures agreement with catalog-valid supplier annotations.",
            "The IXF-generated panel measures controlled cases and includes literal catalog vocabulary.",
            "Protected products and their variants are absent from the training curriculum.",
        ])),
        ("Open work", bullets(state["known_problems"] + state["next_steps"])),
    ]
    report_dir = task / "deliverables/CurrentState"
    render(report_dir / f"{SESSION}.html", "ETIM Teacher session", "December 2, 2026 · " +
           str(elapsed_seconds) + " experimental seconds recorded", sections)
    render(report_dir / "index.html", "ETIM classification", "Local experimental candidate · " + pointer["release_id"],
           sections[:4] + [("Session report", f'<p><a href="{SESSION}.html">December 2 · Teacher session</a></p>')])
    print(score_path.relative_to(ROOT))


if __name__ == "__main__":
    main()
