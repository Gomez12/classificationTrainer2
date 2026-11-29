"""Record corrected role labels while retaining the original frozen score evidence."""

import argparse
from pathlib import Path
from time import monotonic

from baseline import summarize
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_confidence_fit import rows
from hill_model import assert_inputs
from tasks.ezbaseclassification.deliverables.Cliscript.classify import load_reference
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.catalog_evidence import literal
from teacher import FOLDER, update_current


def audited_rows(original, revisions, catalog):
    sources = rows(original["panel"])
    decisions = {row["id"]: row for row in rows(original["accepted"])}
    if set(decisions) != {row["id"] for row in sources} or not revisions.keys() <= decisions.keys():
        raise ValueError("The label audit must refer to the complete measured archive")
    revisions_done, updated_inputs, retained_outcomes = [], [], []
    for row in sources:
        outcome = decisions[row["id"]]
        changes = {}
        if review := revisions.get(row["id"]):
            if not review["explanation"] or not literal(review["cue"]) or literal(review["cue"]) not in literal(row["evidence"]):
                raise ValueError("A revised outcome needs an independently identifiable source cue")
            expected = review.get("path")
            action = review["action"]
            if action == "correct" and (expected not in catalog.leaves or row["expected"] == expected):
                raise ValueError("The role correction needs a different exact catalog leaf")
            revisions_done.append({"id": row["id"], "before": row["expected"], **review})
            if action == "exclude":
                continue
            if action != "correct":
                raise ValueError("Unknown label-audit action")
            changes = {"expected": expected, "kind": "verified_exact", "group": expected.rpartition("/")[0]}
        updated_inputs.append({**row, **changes})
        retained_outcomes.append({**outcome, **changes})
    return updated_inputs, retained_outcomes, revisions_done


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    started = monotonic()
    _, _, catalog, _, _, _ = load_reference("cpu")
    original = read_json(ROOT / config["original"])
    if catalog.version != original["catalog"]:
        raise ValueError("The matched catalogue changed since the registered assessment")
    inputs, outcomes, audit = audited_rows(original, config["revisions"], catalog)
    key = config["id"]
    output = FOLDER / f"{key}.json"
    write_json(output, {
        **original,
        "original": config["original"], "label_audit": audit,
        "panel": persist(FOLDER / f"{key}-reviewed-inputs.jsonl.gz", inputs),
        "accepted": persist(FOLDER / f"{key}-reviewed-outcomes.jsonl.gz", outcomes),
        "decision_metrics": summarize(outcomes), "new_model_forwards": 0,
        "purpose": "retrospective source-label reconciliation",
        "model_training_eligible": False, "calibration_training_eligible": False,
        "seconds": monotonic() - started,
    })
    update_current(phase="Reconciled held-out source labels against the full catalogue hierarchy",
                   hill_metrics={"retained articles": len(inputs), "label audit actions": len(audit)}, device="cpu",
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)})


if __name__ == "__main__":
    main()
