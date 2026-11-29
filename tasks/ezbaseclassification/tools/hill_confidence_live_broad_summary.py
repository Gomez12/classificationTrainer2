"""Verify broad protected outcomes and confidence on the recorded active CPU preview."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from time import monotonic

from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_confidence_confirm import gap_interval
from hill_confidence_family_calibration import registered_cases, split_keys
from hill_confidence_fit import expit, metrics, rows
from hill_model import assert_inputs
from tasks.ezbaseclassification.deliverables.Cliscript.classify import load_reference
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.confidence_features import log_odds
from teacher import FOLDER, update_current


def summary(records, by_id):
    counts, reasons = Counter(), Counter()
    eligible = sum(bool(row["expected"]) for row in records)
    for row in records:
        has_path = row["prediction"] is not None
        if has_path != (row["confidence"] is not None):
            raise ValueError("The archived result has a probability for the wrong status")
        choice = row["answer"]
        top_option = row["menu"][ord(choice) - ord("A")] if choice != "X" else None
        counts.update({"inputs": 1, "eligible": bool(row["expected"]), "issued": has_path,
                       "exact": has_path and row["prediction"] == row["expected"],
                       "wrong_issued": has_path and row["prediction"] != row["expected"],
                       "eligible_missing_from_menu": bool(row["expected"]) and row["expected"] not in row["menu"],
                       "eligible_review": not has_path and bool(row["expected"]),
                       "review_with_exact_model_leader": not has_path and bool(top_option)
                       and top_option == row["expected"],
                       "correct_review": not has_path and not row["expected"],
                       "controls": not row["expected"]})
        if outcome := row["reason"]:
            reasons[outcome["Code"]] += 1
    confirmed = [by_id[row["id"]] for row in records if row["id"] in by_id]
    forecasts = [row["baseline"] for row in confirmed]
    raw = [row["raw_choice_softmax"] for row in confirmed]
    result = {"counts": counts, "review_reasons": reasons,
              "overall_exact_rate": counts["exact"] / eligible if eligible else None,
              "calibrated": metrics(confirmed, forecasts), "raw_choice_softmax": metrics(confirmed, raw)}
    if confirmed:
        result["paired_brier_difference"] = gap_interval(confirmed, forecasts, raw)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    started = monotonic()
    before = read_json(ROOT / config["receipt"])
    scored = rows(before["accepted"])
    original = rows(before["panel"])
    if len({row["group"] for row in original}) != len(original):
        raise ValueError("The broad confirmation must retain one case per verified family")
    fit_groups = {key for item in config["training_panels"] for row in rows(item) for key in split_keys(row)}
    if any(fit_groups.intersection(split_keys(row)) for row in original):
        raise ValueError("The broad confidence test overlaps the recorded calibration families")
    _, recipe, catalog, _, _, profile = load_reference("cpu")
    if profile is None or before["confidence_profile"] != profile.identifier:
        raise ValueError("The broad outcomes did not use the current signed profile")
    instructions = (ROOT / config["prompt"]).read_text()
    records = registered_cases({"cohorts": {"broad-current": config["receipt"]}},
                               profile, catalog, recipe, instructions)
    issued_scores = {row["id"]: row for row in scored if row["prediction"]}
    indexed = {}
    for record in records:
        result = issued_scores[record["id"]]
        raw = float(expit(log_odds(result["scores"], result["answer"])))
        indexed[record["id"]] = {**record, "raw_choice_softmax": raw}
    if indexed.keys() != issued_scores.keys():
        raise ValueError("A live probability was omitted from the broad confirmation")
    strata = defaultdict(list)
    for row in scored:
        for name in (f"language/{row['fixture_language']}", f"layout/{row['format']}", "all"):
            strata[name].append(row)
    rank = sorted(indexed.values(), key=lambda row: row["baseline"], reverse=True)
    output = FOLDER / f"{config['id']}.json"
    measures = {name: summary(panel, indexed) for name, panel in sorted(strata.items())}
    write_json(output, {"catalog": catalog.version, "profile": profile.identifier, "measures": measures,
                        "highest_wrong_forecasts": [row for row in rank if not row["correct"]][:12],
                        "lowest_exact_forecasts": [row for row in reversed(rank) if row["correct"]][:12],
                        "new_model_forwards": 0, "seconds": monotonic() - started})
    update_current(phase="Measured protected exact outcomes and verified the active confidence forecasts",
                   hill_metrics=measures["all"]["counts"], device="cpu",
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)})


if __name__ == "__main__":
    main()
