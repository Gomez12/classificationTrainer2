"""Publish aggregate ETIM session measures without copying protected evidence."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path

from framework.methodology.state import ROOT, digest, prepare, read_json, task_path, write_json
from framework.reporting.html import bullets, chart, render, table


SESSION = "etim-rank-20261202"
TASK = task_path("etimclassification")
ARTIFACTS = TASK / ".artifacts"
DATASET_FOLDER = TASK / "datasets/checkdata/goldensynthetic"
REPORT = f"deliverables/CurrentState/{SESSION}.html"


def evaluation(path, config, catalog):
    results = read_json(path)
    aggregate = {}
    errors = []
    for name, panel in results["panels"].items():
        rows = panel["rows"]
        comparisons = panel["arms"]
        for arm, metrics in comparisons.items():
            if arm == "baseline":
                continue
            changes = Counter()
            for row in rows:
                expected = row["class_id"]
                incumbent = row["predictions"]["baseline"]
                produced = row["predictions"][arm]
                if incumbent == expected and produced != expected:
                    changes["lost"] += 1
                elif incumbent != expected and produced == expected:
                    changes["gained"] += 1
            metrics["paired_changes"] = {key: changes[key] for key in ("gained", "lost")}
            if not config.get("frozen") or not any(item.get("features") and name == item["name"]
                                                   for item in config["panels"]):
                continue
            failures = [row for row in rows if row["predictions"][arm] != row["class_id"]]
            failures.sort(key=lambda row: row["predictions"][arm] == row["predictions"]["baseline"])
            for row in failures[:3]:
                classes = catalog[row["version"]]["Class"]
                codes = (row["class_id"], row["predictions"]["baseline"], row["predictions"][arm])
                captions = [classes[code]["labels"].get("EN") or code if code else "Abstained" for code in codes]
                errors.append((name, arm, row["version"], *captions))
        aggregate[name] = {"cases": panel["cases"], "seconds": panel["seconds"],
                           "paired_cases_per_minute": panel["paired_cases_per_minute"], "arms": comparisons}
    return {"panels": aggregate, "complete": results["complete"], "seconds": results["seconds"]}, errors


def dataset_scope():
    panels = {}
    for suffix in ("authored", "reviewed", "supplier-frozen", "transfer-authored", "transfer-supplier"):
        path = ARTIFACTS / f"{SESSION}-{suffix}.jsonl"
        if not path.exists():
            continue
        with path.open() as stream:
            rows = [json.loads(line) for line in stream]
        panels[suffix] = {"sha256": digest(path), "cases": len(rows),
                          "groups": len({row["group_id"] for row in rows}),
                          "families": len({row["catalog_group"] for row in rows}),
                          "expected_feature_values": sum(len(row.get("features_expected", {})) for row in rows),
                          "locales": dict(Counter(row["locale"] for row in rows)),
                          "versions": dict(Counter(row["version"] for row in rows))}
    source = DATASET_FOLDER / "rank-confirmation-v1.tsv"
    manifest = source.with_suffix(".manifest.json")
    transfer_source = DATASET_FOLDER / "rank-transfer-v1.tsv"
    write_json(manifest, {"session": SESSION, "source": source.name, "source_sha256": digest(source),
                          "transfer_source": transfer_source.name if transfer_source.exists() else None,
                          "transfer_source_sha256": digest(transfer_source) if transfer_source.exists() else None,
                          "supplier_records": "Local only", "panels": panels,
                          "reviewed": "Independently checked subset of frozen supplier examples"})
    return panels, manifest.relative_to(TASK).as_posix()


def training_results(runs):
    result, checkpoints = {}, []
    for run in runs:
        if run["command"][2:4] != ["-m", "tools.fit_etim"]:
            continue
        root = ARTIFACTS / run["id"]
        file = root / "metrics.json"
        if not file.exists():
            continue
        metrics = read_json(file)
        kind = run.get("train_kind", "class")
        scope = {}
        for label, outcome in metrics.get("extra_evaluations", {}).items():
            details = outcome["metrics"].get(kind, {})
            scope[label] = {"cases": details.get("cases"), "matched": details.get("true_positive"),
                            "eligible": details.get("eligible"), "filled": details.get("filled"),
                            "abstained": details.get("abstained"),
                            "peak_gpu_bytes": metrics["evaluations"].get(label, {}).get("peak_gpu_bytes")}
        result[run["id"]] = scope
        for directory in sorted(root.glob("step-*")):
            weights = directory / "adapter_model.safetensors"
            if weights.exists():
                checkpoints.append({"id": f'{run["id"]}/{directory.name}', "sha256": digest(weights),
                                    "directory": directory.relative_to(TASK).as_posix()})
    return result, checkpoints


def persist_state(report, manifest, runs, checkpoints, decision, elapsed):
    observed = prepare(TASK)
    state = observed["state"]
    for key in ("input_fingerprints", "reference_fingerprints", "dataset_manifest_fingerprints"):
        state[key] = observed[key]
    state["experiments"] = list(dict.fromkeys([*state["experiments"],
                                             *(f'experiments/runs/{run["id"]}.json' for run in runs)]))
    state["checkpoints"] = list(dict.fromkeys([*state["checkpoints"], *(item["directory"] for item in checkpoints)]))
    state["evaluations"] = list(dict.fromkeys([*state["evaluations"], report]))
    state["datasets"][SESSION] = {"manifest": manifest}
    state["next_steps"] = decision["next_steps"]
    if candidate := decision.get("candidate_pointer"):
        pointer = read_json(TASK / candidate)
        state.setdefault("experimental_candidates", {})[pointer["release_id"]] = {
            "pointer": candidate, "evaluation": report, "manifest_sha256": pointer["manifest_sha256"]
        }
    state["sessions"] = [entry for entry in state["sessions"] if entry["id"] != SESSION]
    state["sessions"].append({"id": SESSION, "budget_seconds": 3600, "experimental_seconds": elapsed,
                              "report": REPORT, "evaluation": report, "decision": decision["decision"],
                              "completed_at": datetime.now(timezone.utc).isoformat()})
    path = TASK / "TASK_STATE.json"
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(state, ensure_ascii=True, indent=2) + "\n")
    pending.replace(path)
    index_path = ROOT / "PROJECT_INDEX.json"
    index = read_json(index_path)
    index["tasks"]["etimclassification"]["latest_session"] = SESSION
    if decision.get("candidate_pointer"):
        index["tasks"]["etimclassification"]["latest_experimental_candidate"] = pointer["release_id"]
    write_json(index_path, index)
    return state


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("confirmation", type=Path)
    cli.add_argument("decision", type=Path)
    args = cli.parse_args()
    config = read_json(args.confirmation)
    decision = read_json(args.decision)
    catalog = read_json(ARTIFACTS / "catalogs.json")
    runs = [read_json(path) for path in sorted((TASK / "experiments/runs").glob(f"{SESSION}-*.json"))]
    frozen, errors = evaluation(ARTIFACTS / f'{config["id"]}.json', config, catalog)
    panels, manifest = dataset_scope()
    training, checkpoints = training_results(runs)
    summaries, transfer_confirmations = {}, {}
    for run in runs:
        path = ARTIFACTS / f'{run["id"]}-summary.json'
        if path.exists():
            summaries[run["id"]] = read_json(path)
        if run["command"][2:4] == ["-m", "tools.rank_evaluate"] and run["id"] != config["id"]:
            path = ARTIFACTS / f'{run["id"]}.json'
            if path.exists():
                metrics, transfer_errors = evaluation(path, run, catalog)
                if run.get("frozen"):
                    transfer_confirmations[run["id"]] = metrics
                    errors.extend(transfer_errors)
                else:
                    summaries[run["id"]] = metrics
        if run["command"][2:4] in (["-m", "tools.rank_feature_eval"], ["-m", "tools.wide_calibration"]):
            path = ARTIFACTS / f'{run["id"]}.json'
            if path.exists():
                metrics = read_json(path)
                if "panels" in metrics:
                    summaries[run["id"]] = {
                        panel: {arm: {cut: value["metrics"] for cut, value in options.items()}
                                for arm, options in comparison.items() if arm != "rows"}
                        for panel, comparison in metrics["panels"].items()
                    }
                else:
                    summaries[run["id"]] = metrics["metrics"]
    elapsed = round(sum(run["elapsed_seconds"] for run in runs), 1)
    output = f'experiments/evaluations/{config["id"]}.json'
    write_json(TASK / output, {"session": SESSION, "budget_seconds": 3600, "experimental_seconds": elapsed,
                              "frozen": frozen, "policies": config["policies"], "source_checkpoints": config["checkpoints"],
                              "training": training, "checkpoints": checkpoints, "development": summaries,
                              "transfer_confirmations": transfer_confirmations,
                              "decision": decision})
    state = persist_state(output, manifest, runs, checkpoints, decision, elapsed)
    measured, trend, feature_rows = [], [], []
    all_frozen = dict(frozen["panels"])
    for trial in transfer_confirmations.values():
        all_frozen.update(trial["panels"])
    for panel, content in all_frozen.items():
        for arm, report in content["arms"].items():
            cls = report["class"]
            audited = report.get("audited_features")
            measured.append((panel, arm, f'{cls["exact"]}/{cls["cases"]}', f'{cls["group_exact"]:.1%}',
                             cls["offered"], cls["tail_exact"], cls["abstained"]))
            trend.append((f"{panel} · {arm}", cls["group_exact"], cls["cases"]))
            if audited is not None:
                feature_rows.append((panel, arm, f'{audited["matched"]}/{audited["expected"]}',
                                     f'{audited["matched"]}/{audited["expected_given_correct_class"]}',
                                     f'{audited["matched"]}/{audited["emitted"]}', report["runtime"]["valid"]))
    sections = [
        ("Candidate", bullets([f'{state["candidate"]} · ETIM task {state["task_version"]} · Framework {state["framework_version"]}',
                               "LFM3-1.7B. Experimental retrieval pool of 256 and up to 128 options per feature.",
                               decision["decision"]])),
        ("Environment and inputs", bullets([
            "Local RTX 5090 with 32 GB of VRAM. Class and feature LoRA use the existing pinned base model.",
            "Input, reference snapshots and Task Definition fingerprints matched the previous session at startup.",
            "The source parsers read independent Dutch and German DirtyInput XML examples deterministically.",
        ])),
        ("Frozen exact class results", chart(trend) + table(("Panel", "Policy", "Exact", "Group-weighted accuracy",
                                                           "Class offered", "Exact from beyond 64", "Abstained"), measured)),
        ("Audited feature results", table(("Panel", "Policy", "Matches / expected", "Matches / expected given correct class",
                                          "Matches / emitted on audited codes", "Catalog-valid outputs"), feature_rows)),
        ("Confirmation scope", table(("Panel", "Cases", "Product groups", "ETIM families", "Audited values", "ETIM releases"),
                                    [(key, value["cases"], value["groups"], value["families"],
                                      value["expected_feature_values"], ", ".join(value["versions"]))
                                     for key, value in panels.items()]) + bullets([
            "Supplier annotations remain provisional outside the reviewed product subset.",
            "The manually reviewed real panel is a subset of the frozen supplier panel.",
            "The authored panel contains independent synthetic products with their declared feature values.",
        ])),
        ("Training checkpoints", table(("Experiment", "Checkpoint", "Exact", "Eligible", "Abstentions", "Peak GPU GiB"),
            [(run, label, m["matched"], m["eligible"], m["abstained"],
              f'{m["peak_gpu_bytes"] / 2**30:.1f}' if m["peak_gpu_bytes"] else "—")
             for run, steps in training.items() for label, m in steps.items()])),
        ("Confirmation throughput", table(("Panel", "Cases", "Seconds", "Paired cases per minute"),
                                         [(panel, row["cases"], f'{row["seconds"]:.1f}',
                                           f'{row["paired_cases_per_minute"]:.1f}')
                                          for panel, row in all_frozen.items()])),
        ("Representative errors", table(("Panel", "Policy", "Release", "Expected", "Baseline", "Challenger"), errors)),
        ("Experimental timeline", table(("Run", "Status", "Seconds", "Hypothesis"),
                                          [(run["id"], run["status"], run["elapsed_seconds"], run["hypothesis"])
                                           for run in runs])),
        ("Findings", bullets(decision["assessment"])),
        ("Next priorities", bullets(decision["next_steps"])),
    ]
    render(TASK / REPORT, "ETIM Teacher session", f"December 2, 2026 · {elapsed:.1f} recorded experiment seconds", sections)
    render(TASK / "deliverables/CurrentState/index.html", "ETIM classification", f'Candidate {state["candidate"]}',
           sections[:6] + [("Session reports", '<p><a href="etim-rank-20261202.html">Latest session</a> · '
                                               '<a href="etim-half-20261202.html">Previous session</a></p>')])
    print(output)


if __name__ == "__main__":
    main()
