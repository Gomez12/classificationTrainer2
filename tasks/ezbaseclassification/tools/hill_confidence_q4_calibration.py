"""Fit and confirm probabilities on native GGUF scores from matching package builds."""

import argparse
from collections import Counter
from pathlib import Path
from time import monotonic

import numpy as np

from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_confidence_confirm import evaluate
from hill_confidence_family_calibration import split_keys
from hill_confidence_fit import cross_validate, expit, fit, report_cohorts, rows
from hill_model import assert_inputs
from tasks.ezbaseclassification.deliverables.Cliscript.classify import load_reference, terms
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.confidence_context import ConfidenceContext
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.confidence_features import features
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.confidence_pasted_supplier import confidence_evidence
from teacher import FOLDER, update_current

from runtime.product_names import DESCRIPTION_FIELDS, TITLE_FIELDS
from runtime.role_retrieval import product_fields


def cases_from_archive(cohort, entry, catalog, context):
    source = {row["id"]: row for row in rows(entry["panel"])}
    outcomes = rows(entry["accepted"])
    if set(source) != {row["id"] for row in outcomes}:
        raise ValueError("The GGUF score archive omitted a source article")
    issued = []
    for row in outcomes:
        article = source[row["id"]]
        if any(article[key] != row[key] for key in ("expected", "group", "language", "format", "menu")):
            raise ValueError("The fingerprints pair different article outcomes")
        chosen = row["prediction"]
        if chosen is None:
            continue
        if row["status"] != "classified" or not row["reference_key"] or not row["scores"]:
            raise ValueError("An issued GGUF decision lacks its actual forward")
        evidence = confidence_evidence(article["evidence"], terms)
        expected = article["expected"]
        issued.append({
            "id": row["id"], "group": row["group"], "cohort": cohort,
            "family": expected.rpartition("/")[0] if expected else None,
            "source": article.get("supplier_group") or cohort, "format": row["format"],
            "language": row["fixture_language"], "keys": sorted(split_keys(article)),
            "prediction": chosen, "expected": expected, "correct": chosen == expected,
            "features": features(evidence, row["menu"], row["scores"], row["answer"],
                                 catalog, terms, product_fields, context),
        })
    return list(source.values()), issued


def load_cases(config, catalog, context):
    all_sources, observations, origins = [], [], []
    backend = None
    for descriptor in config["measurements"]:
        original = descriptor["path"]
        if digest(ROOT / original) != descriptor["sha256"]:
            raise ValueError("A GGUF measurement receipt changed")
        archive = read_json(ROOT / original)
        if backend is None:
            backend = archive["backend"]
        if archive["backend"] != backend or archive["catalog"] != catalog.version:
            raise ValueError("The GGUF score archives identify different backend builds or catalogs")
        for unit, entry in archive["cohorts"].items():
            cohort = unit.rsplit("-", 1)[0]
            source, cases = cases_from_archive(cohort, entry, catalog, context)
            all_sources.extend(source)
            observations.extend(cases)
            origins.append({"unit": unit, "cohort": cohort, "inputs": len(source), "issued": len(cases)})
    if not backend or not observations:
        raise ValueError("GGUF calibration requires measured outcomes")
    if len({row["id"] for row in all_sources}) != len(all_sources):
        raise ValueError("A GGUF article appears in multiple work units")
    return backend, all_sources, observations, origins


def threshold_counts(cases, probabilities, threshold):
    exact = np.array([case["correct"] for case in cases], dtype=bool)
    retained = probabilities >= threshold
    return {
        "issued": len(cases), "exact": int(exact.sum()),
        "retained": int(retained.sum()), "retained_exact": int((retained & exact).sum()),
        "wrong_issued": int((~exact).sum()), "retained_wrong": int((retained & ~exact).sum()),
    }


def select_threshold(cases, probabilities):
    native = np.array([case["cohort"].startswith("native") for case in cases], dtype=bool)
    native_cases = [case for case, keep in zip(cases, native) if keep]
    admissible = []
    for threshold in (i / 20 for i in range(19)):
        overall = threshold_counts(cases, probabilities, threshold)
        original = threshold_counts(native_cases, probabilities[native], threshold)
        if (20 * overall["retained_exact"] >= 19 * overall["exact"]
                and 10 * original["retained_exact"] >= 9 * original["exact"]):
            admissible.append({"threshold": threshold, "overall": overall, "native": original})
    return min(admissible, key=lambda entry: (entry["overall"]["retained_wrong"],
                                               -entry["overall"]["retained_exact"],
                                               entry["threshold"]))


def fit_adjusted(config, sources, cases, output):
    blocked = {key for panel in config["reserved_panels"] for row in rows(panel) for key in split_keys(row)}
    all_source_keys = {key for row in sources for key in split_keys(row)}
    if blocked.intersection(all_source_keys):
        raise ValueError("A protected article or family appears in the GGUF calibration inputs")
    profiles, diagnostics, thresholds = {}, {}, {}
    for name, settings in config["candidate_profiles"].items():
        options = {"native_share": None, **settings}
        profiles[name] = fit(cases, **options)
        diagnostics[name] = {}
        for mode in ("group", "source"):
            evaluated, probability = cross_validate(cases, mode=mode, **options)
            diagnostics[name][mode] = report_cohorts(evaluated, probability)
            if mode == "source":
                thresholds[name] = select_threshold(evaluated, probability)
    profiles["base_rate"] = fit(cases, "base_rate", 0.0)
    raw = report_cohorts(cases, expit(np.array([row["features"][0] for row in cases])))
    return {
        "profiles": profiles, "fold_metrics": diagnostics, "raw_choice_softmax": raw,
        "source_fold_thresholds": thresholds,
        "fit_input_keys": sorted(all_source_keys),
        "fit_cohorts": Counter(case["cohort"] for case in cases),
        "fit_trace": persist(output.with_suffix(".jsonl.gz"), cases),
    }


def confirm(config, backend, sources, cases, output):
    frozen = read_json(ROOT / config["fitted"])
    if frozen["backend"] != backend:
        raise ValueError("The GGUF fit and confirmation archives use different native backend builds")
    trained = {tuple(pair) for pair in frozen["fit_input_keys"]}
    for row in sources:
        if trained.intersection(split_keys(row)):
            raise ValueError("A protected GGUF evaluation article overlaps the calibration inputs")
    profile = frozen["profiles"][config["candidate"]]
    constant = frozen["profiles"]["base_rate"]
    threshold = frozen["source_fold_thresholds"][config["candidate"]]["threshold"]
    reports = {}
    for name in sorted({case["cohort"] for case in cases}):
        subset = [case for case in cases if case["cohort"] == name]
        report, probability, _ = evaluate(subset, profile, constant)
        reports[name] = {**report, "threshold_counts": threshold_counts(subset, probability, threshold)}
    overall, fitted, raw = evaluate(cases, profile, constant)
    high = [sum(score >= 0.8 and not case["correct"] for case, score in zip(cases, values))
            for values in (raw.tolist(), fitted.tolist())]
    trace = [{**case, "probability": float(probability), "raw_choice_softmax": float(baseline)}
             for case, probability, baseline in zip(cases, fitted, raw)]
    return {
        "fitted": config["fitted"], "candidate": config["candidate"],
        "reports": reports, "overall": overall, "wrong_above_0_8_raw_and_calibrated": high,
        "threshold": threshold, "threshold_counts": threshold_counts(cases, fitted, threshold),
        "trace": persist(output.with_suffix(".jsonl.gz"), trace),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    began = monotonic()
    _, _, catalog, _, _, _ = load_reference("cpu")
    context = ConfidenceContext(catalog, terms, TITLE_FIELDS, DESCRIPTION_FIELDS, include_inline=True)
    backend, sources, cases, origins = load_cases(config, catalog, context)
    output = FOLDER / f"{config['id']}.json"
    if config["operation"] == "fit":
        payload = fit_adjusted(config, sources, cases, output)
    else:
        payload = confirm(config, backend, sources, cases, output)
    write_json(output, {**payload, "catalog": catalog.version, "backend": backend,
                        "origins": origins, "inputs": len(sources), "issued": len(cases),
                        "new_model_forwards": 0, "seconds": monotonic() - began})
    update_current(phase="Measured probabilities against archived native GGUF decisions",
                   hill_metrics={"inputs": len(sources), "issued outcomes": len(cases)},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
