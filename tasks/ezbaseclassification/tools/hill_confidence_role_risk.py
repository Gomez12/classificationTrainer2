"""Describe verified error and coverage at fixed confidence thresholds for the active preview."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from time import monotonic

from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_confidence_family_calibration import registered_cases
from hill_confidence_fit import metrics, rows
from hill_model import assert_inputs
from tasks.ezbaseclassification.deliverables.Cliscript.classify import load_reference, terms
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.sold_subject import SoldSubjectEvidence
from teacher import FOLDER, update_current


THRESHOLDS = (0.0, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 0.95)


def risk_curve(cases):
    output = {}
    for threshold in THRESHOLDS:
        retained = [row for row in cases if row["baseline"] >= threshold]
        exact = sum(row["correct"] is True for row in retained)
        wrong = sum(row["correct"] is False for row in retained)
        output[str(threshold)] = {"issued": len(retained), "known_exact": exact, "known_wrong": wrong,
                                  "unadjudicated": len(retained) - exact - wrong}
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    began = monotonic()
    _, recipe, catalog, _, _, profile = load_reference("cpu")
    if profile is None or profile.identifier != config["profile_id"] or recipe.get("sold_subject_review") is not True:
        raise ValueError("The active role1 preview differs from the registered confidence analysis")
    role = SoldSubjectEvidence(catalog, terms)
    instructions = (ROOT / config["prompt"]).read_text()
    measured = registered_cases(config, profile, catalog, recipe, instructions, role)
    by_cohort, results, traces = defaultdict(list), {}, []
    for row in measured:
        by_cohort[row["cohort"]].append(row)
    global_ids = set()
    for name, path in config["cohorts"].items():
        receipt = read_json(ROOT / path)
        source = {row["id"]: row for row in rows(receipt["panel"])}
        if global_ids.intersection(source):
            raise ValueError("The same source article was repeated between risk cohorts")
        global_ids.update(source)
        partial = name in config["partial_cohorts"]
        already_referred = sum(row["reason"] == {"Code": "contradictory_product_context"}
                               for row in rows(receipt["accepted"]))
        eligible, kept, referred = Counter(), [], []
        for case in by_cohort[name]:
            original = source[case["id"]]
            outcome = case["correct"]
            if partial and not case["expected"] and case["prediction"] != original.get("forbidden_reference"):
                outcome = None
            entry = {**case, "correct": outcome}
            if case["features"][0] or case["features"][1]:
                referred.append(entry)
            else:
                kept.append(entry)
            eligible.update({"archived_issues": 1, "known_outcomes": outcome is not None})
        known = [row for row in kept if row["correct"] is not None]
        highest = sorted((row for row in known if not row["correct"]), key=lambda row: row["baseline"], reverse=True)
        results[name] = {"inputs": len(source), "verified_exact_inputs": sum(bool(row["expected"]) for row in source.values()),
                         "role_changes_in_replay": len(referred), "role_reviews_in_archive": already_referred,
                         "archive": dict(eligible), "original_issue_curve": risk_curve(kept + referred),
                         "active_issue_curve": risk_curve(kept),
                         "active_forecast_metrics_on_adjudicable_issues": metrics(known, [row["baseline"] for row in known]),
                         "highest_known_errors": highest[:4], "partial_labels": partial}
        traces.extend({**row, "referred_by_policy": False} for row in kept)
        traces.extend({**row, "referred_by_policy": True} for row in referred)
    output = FOLDER / f"{config['id']}.json"
    write_json(output, {"catalog": catalog.version, "profile": profile.identifier, "thresholds": THRESHOLDS,
                        "cohorts": results, "unique_cases": len(global_ids),
                        "trace": persist(output.with_suffix(".jsonl.gz"), traces),
                        "new_model_forwards": 0, "seconds": monotonic() - began})
    update_current(phase="Measured known wrong issues and exact retention at fixed confidence thresholds",
                   hill_metrics={"source articles compared": len(global_ids), "scoped confidence cohorts": len(results)},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
