"""Reconstruct supplemental Teacher comparisons with declared fitting exposure."""

import argparse
from collections import Counter
from pathlib import Path
from time import monotonic

from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_catalog_coverage_inventory import compatible_model_rows
from hill_catalog_replay_inventory import summarize_inventory, verified_json
from hill_confidence_fit import rows
from hill_confidence_measure import load_reference
from hill_model import assert_inputs
from teacher import FOLDER, TASK, update_current
from training_evidence_identity import training_evidence_key


def reconstruct(trace, catalog):
    history = list(compatible_model_rows(trace, catalog))
    run = Path(trace["path"]).stem
    config = read_json(TASK / f"experiments/configs/{run}.json")
    panel = config.get("plan") or config["panel"]
    indexed = {row["id"]: row for row in rows(panel)}
    if len(history) != trace["records"] or len({row["id"] for row in history}) != len(history):
        raise ValueError(f"Incomplete archived supplemental trace: {run}")
    for archived in history:
        original = indexed[archived["id"]]
        if any(original[key] != archived[key] for key in ("expected", "group", "format")):
            raise ValueError(f"Original input changed for {archived['id']}")
        evidence = original.get("original_evidence") or original["evidence"]
        if not evidence or not original["expected"]:
            raise ValueError(f"Missing supplemental exact evidence for {archived['id']}")
        yield {**original, "evidence": evidence, "historical_trace": trace["path"], "frozen_source": panel["path"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    started = monotonic()
    _, recipe, catalog, checkpoint, _, profile = load_reference("cpu")
    manifest = verified_json(config["inventory"])
    if (catalog.version != config["catalog"] or recipe["checkpoint"] != config["adapter"]
            or profile is None or profile.identifier != config["confidence_profile"]):
        raise ValueError("The supplemental inventory belongs to a different preview")
    events = read_json(checkpoint / "training.json")["events"]
    fitted_leaves = {row["expected"] for row in events if row.get("expected") and row.get("answer") != "X"}
    protected = rows(config["protected_archive"])
    used_cases = {row["id"] for row in protected}
    used_paths = {row["expected"] for row in protected}
    used_evidence = {training_evidence_key(row) for row in protected}
    partitions, rejected = {"unfitted_leaf": [], "fitted_leaf": []}, Counter()
    by_trace = {name: [] for name in partitions}
    for trace in manifest["diagnostic_model_traces"]:
        part = "fitted_leaf" if trace["fitted_leaf"] else "unfitted_leaf"
        by_trace[part].append(trace)
        for row in reconstruct(trace, catalog):
            leaf = row["expected"]
            if leaf not in catalog.nodes or (leaf in fitted_leaves) != trace["fitted_leaf"]:
                raise ValueError(f"Supplemental fitting exposure changed: {row['id']}")
            if row["id"] in used_cases or leaf in used_paths:
                raise ValueError(f"Supplemental exact path or case repeats: {row['id']}")
            used_cases.add(row["id"])
            used_paths.add(leaf)
            identity = training_evidence_key(row)
            if identity in used_evidence:
                rejected[part] += 1
                continue
            used_evidence.add(identity)
            partitions[part].append(row)
    reports = {}
    for name, cases in partitions.items():
        output = FOLDER / f"{config['id']}-{name}"
        inventory = output.with_suffix(".json")
        write_json(inventory, {"model_traces": by_trace[name]})
        reports[name] = {**summarize_inventory(cases),
                         "case_groups": len({row["group"] for row in cases}),
                         "paths": len({row["expected"] for row in cases}),
                         "corpus": persist(output.with_suffix(".jsonl.gz"), cases),
                         "archive_traces": {"path": inventory.relative_to(ROOT).as_posix(), "sha256": digest(inventory)}}
    output = FOLDER / f"{config['id']}.json"
    seconds = monotonic() - started
    write_json(output, {"catalog": catalog.version, "partitions": reports, "duplicate_evidence_exclusions": rejected,
                        "seconds": seconds})
    update_current(phase="Verified additional archived Teacher cases and their fitting exposure",
                   hill_metrics={name: report["paths"] for name, report in reports.items()}, device="cpu",
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)})


if __name__ == "__main__":
    main()
