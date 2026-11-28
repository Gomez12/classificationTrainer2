"""Evaluate a frozen confidence configuration without fitting to confirmation outcomes."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys
from time import monotonic

import numpy as np

from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_confidence_fit import aliases, evidence_rows, expit, metrics, predict, rows
from hill_model import assert_inputs
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.confidence_context import (
    CONTEXT_FEATURES,
    ConfidenceContext,
)
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.confidence_inline import INLINE_FEATURES
from teacher import FOLDER, RELEASE, update_current


def ambiguity(cohort):
    counts = Counter()
    for row in rows(cohort["accepted"]):
        if row["prediction"] or row["answer"] == "X" or not row["scores"]:
            continue
        counts["ambiguous"] += 1
        expected = row["expected"]
        if expected:
            counts["eligible"] += 1
            counts["eligible_option_listed"] += expected in row["menu"]
            ranked = sorted((letter for letter in row["scores"] if letter != "X"),
                            key=row["scores"].get, reverse=True)
            paths = [row["menu"][ord(letter) - ord("A")] for letter in ranked[:5]]
            counts["eligible_exact_top_five"] += expected in paths
        else:
            counts["expected_review"] += 1
    return counts


def gap_interval(cases, left, right):
    grouped = defaultdict(list)
    for case, first, second in zip(cases, left, right):
        y = float(case["correct"])
        grouped[case["group"]].append((first - y) ** 2 - (second - y) ** 2)
    means = np.array([np.mean(values) for values in grouped.values()])
    sample = np.random.default_rng(61128).choice(means, size=(2000, len(means)), replace=True)
    bounds = np.quantile(sample.mean(axis=1), [0.025, 0.975])
    return {"estimate": float(means.mean()), "group_bootstrap_95pct": bounds.tolist()}


def evaluate(cases, profile, constant, previous=None):
    new = predict(profile, cases)
    raw = expit(np.array([row["features"][0] for row in cases]))
    baseline = predict(constant, cases)
    report = {
        "calibrated": metrics(cases, new), "raw_choice_softmax": metrics(cases, raw),
        "constant": metrics(cases, baseline),
        "brier_difference_from_raw": gap_interval(cases, new, raw),
        "brier_difference_from_constant": gap_interval(cases, new, baseline),
    }
    if previous is not None:
        old = predict(previous, cases)
        report["previous_calibration"] = metrics(cases, old)
        report["brier_difference_from_previous_calibration"] = gap_interval(cases, new, old)
    return report, new, raw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    started = monotonic()
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog, terms
    from runtime.product_names import DESCRIPTION_FIELDS, TITLE_FIELDS
    from runtime.role_retrieval import product_fields

    catalog = Catalog(ROOT / config["current_catalog"])
    fit_result = read_json(ROOT / config["fitted"])["profiles"]
    profile = fit_result[config["candidate"]]
    constant = fit_result[config["constant"]]
    previous = None
    if alternative := config.get("previous_calibration"):
        previous = read_json(ROOT / alternative["fitted"])["profiles"][alternative["candidate"]]
    predictors = [profile, previous] if previous is not None else [profile]
    feature_names = {name for value in predictors for name in value["feature_order"]}
    inline_enabled = bool(feature_names.intersection(INLINE_FEATURES))
    context = (ConfidenceContext(catalog, terms, TITLE_FIELDS, DESCRIPTION_FIELDS, include_inline=inline_enabled)
               if inline_enabled or feature_names.intersection(CONTEXT_FEATURES) else None)
    archive = read_json(ROOT / config["archive"])["cohorts"]
    excluded = {alias for panel in config["training_panels"] for row in rows(panel) for alias in aliases(row)}
    confirmed, measurements, suggestions, trace = {}, {}, {}, []
    for name in config["cohorts"]:
        scope = archive[name]
        anything = [row["id"] for row in rows(scope["panel"]) if excluded.intersection(aliases(row))]
        if anything:
            raise ValueError(f"Protected confirmation shares calibration train groups: {name}")
        confirmed[name] = list(evidence_rows(name, scope, catalog, terms, product_fields, set(), context))
        cases = confirmed[name]
        suggestions[name] = ambiguity(scope)
        if not cases:
            measurements[name] = {"calibrated": {"cases": 0}}
            continue
        measurements[name], calibrated, raw = evaluate(cases, profile, constant, previous)
        if scope.get("confidence_profile") and scope["confidence_profile"] == config.get(
            "runtime_profile_id", scope["confidence_profile"]
        ):
            online = {row["id"]: row["confidence"] for row in rows(scope["accepted"])}
            if any(online[row["id"]] is None or abs(online[row["id"]] - value) > 0.000051
                   for row, value in zip(cases, calibrated)):
                raise ValueError(f"The runtime probabilities diverged from the frozen calibration formula: {name}")
            measurements[name]["runtime_probabilities_verified"] = len(cases)
        trace.extend({**row, "confidence": float(p), "raw_choice_softmax": float(q)}
                     for row, p, q in zip(cases, calibrated, raw))
    pool_measurements = {}
    for name, cohorts in config["summaries"].items():
        combined = [row for cohort in cohorts for row in confirmed[cohort]]
        pool_measurements[name] = evaluate(combined, profile, constant, previous)[0]
    output = FOLDER / f"{config['id']}.json"
    report = {
        "catalog": catalog.version, "candidate": config["candidate"], "constant": config["constant"],
        "previous_calibration": config.get("previous_calibration"),
        "measures": measurements, "summaries": pool_measurements, "ambiguous_diagnostic": suggestions,
        "evaluated_issued": len(trace), "new_model_forwards": 0,
        "trace": persist(output.with_suffix(".jsonl.gz"), trace), "seconds": monotonic() - started,
    }
    write_json(output, report)
    update_current(phase="Scored the frozen confidence candidate on independent confirmed articles",
                   hill_metrics={"confidence confirmation decisions": len(trace)},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
