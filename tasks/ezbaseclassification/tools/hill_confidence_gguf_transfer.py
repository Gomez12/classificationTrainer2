"""Check confidence transfer on matched CPU and GGUF decisions."""

import argparse
from pathlib import Path
from statistics import median
from time import monotonic

from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_confidence_confirm import gap_interval
from hill_confidence_fit import metrics, predict, rows
from hill_confidence_q4_calibration import load_cases
from hill_model import assert_inputs
from tasks.ezbaseclassification.deliverables.Cliscript.classify import load_reference, terms
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.confidence_context import ConfidenceContext
from teacher import FOLDER, update_current

from runtime.product_names import DESCRIPTION_FIELDS, TITLE_FIELDS


def traces(config, cases, profile, candidate):
    observed = {}
    for receipt in config["measurements"]:
        archive = read_json(ROOT / receipt["path"])
        for unit in archive["cohorts"].values():
            baseline = read_json(ROOT / unit["float32_source"])
            if baseline.get("confidence_profile") not in config["compatible_archive_profiles"]:
                raise ValueError("The original decisions use a different CPU calibration profile")
            for row in rows(baseline["accepted"]):
                if row["id"] in observed:
                    raise ValueError("The transfer replay found a repeated CPU outcome")
                observed[row["id"]] = row
    alternative = predict(candidate, cases) if candidate else [None] * len(cases)
    result = []
    for case, fitted in zip(cases, alternative):
        original = observed[case["id"]]
        if case["expected"] != original["expected"] or case["group"] != original["group"]:
            raise ValueError("The transfer experiment paired different article labels")
        if case["prediction"] != original["prediction"] or original["confidence"] is None:
            continue
        result.append({**case, "float32_probability": original["confidence"],
                       "gguf_with_cpu_profile": profile.probability(case["features"]),
                       "gguf_fitted": float(fitted) if fitted is not None else None})
    if not result:
        raise ValueError("No matching issued decisions include an actual CPU probability")
    return result


def measure(cases, alternative):
    reference = [case["float32_probability"] for case in cases]
    projected = [case["gguf_with_cpu_profile"] for case in cases]
    error = [abs(a - b) for a, b in zip(reference, projected)]
    result = {
        "paired_issued": len(cases), "median_probability_shift": median(error),
        "max_probability_shift": max(error), "shifts_over_0_05": sum(entry > 0.05 for entry in error),
        "cpu_reference": metrics(cases, reference), "cpu_profile_on_gguf": metrics(cases, projected),
        "projected_brier_difference": gap_interval(cases, projected, reference),
    }
    if alternative:
        direct = [case["gguf_fitted"] for case in cases]
        result.update(gguf_fitted=metrics(cases, direct),
                      fitted_brier_difference=gap_interval(cases, direct, reference),
                      fitted_difference_from_projection=gap_interval(cases, direct, projected))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    began = monotonic()
    _, _, catalog, _, _, profile = load_reference("cpu")
    if profile is None or profile.identifier != config["cpu_profile"]:
        raise ValueError("The selected CPU confidence profile changed")
    context = ConfidenceContext(catalog, terms, TITLE_FIELDS, DESCRIPTION_FIELDS, include_inline=True)
    backend, inputs, issued, _ = load_cases(config, catalog, context)
    candidate = None
    if fitted := config.get("gguf_fit"):
        report = read_json(ROOT / fitted["path"])
        if report["backend"] != backend:
            raise ValueError("The calibration and transfer experiment use different GGUF weights or engines")
        candidate = report["profiles"][fitted["candidate"]]
    comparable = traces(config, issued, profile, candidate)
    cohorts = {case["cohort"] for case in comparable}
    output = FOLDER / f"{config['id']}.json"
    write_json(output, {
        "catalog": catalog.version, "cpu_profile": profile.identifier, "backend": backend,
        "inputs": len(inputs), "gguf_issued": len(issued), "overall": measure(comparable, candidate),
        "cohorts": {name: measure([case for case in comparable if case["cohort"] == name], candidate)
                    for name in sorted(cohorts)},
        "trace": persist(output.with_suffix(".jsonl.gz"), comparable),
        "new_model_forwards": 0, "seconds": monotonic() - began,
    })
    update_current(phase="Compared confidence against actual paired CPU decisions",
                   hill_metrics={"matching issued outcomes": len(comparable)},
                   device="cpu", provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)})


if __name__ == "__main__":
    main()
