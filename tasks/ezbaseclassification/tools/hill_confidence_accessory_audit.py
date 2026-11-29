"""Measure confidence on accessory articles with and without specific host evidence."""

import argparse
from collections import defaultdict
from pathlib import Path
from time import monotonic

from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_confidence_accessory_features import FEATURES, AccessoryEvidence
from hill_confidence_family_calibration import registered_cases
from hill_confidence_fit import metrics
from hill_model import assert_inputs
from tasks.ezbaseclassification.deliverables.Cliscript.classify import load_reference, terms
from teacher import FOLDER, update_current


def measure(cases):
    grouped = defaultdict(list)
    for case in cases:
        if any(case["features"]):
            grouped["any accessory signal"].append(case)
        for name, active in zip(FEATURES, case["features"]):
            if active:
                grouped[name].append(case)
    return {
        name: {
            **metrics(selected, [case["baseline"] for case in selected]),
            "wrong_at_least_0_8": sum(not case["correct"] and case["baseline"] >= 0.8 for case in selected),
            "high_confidence_errors": sorted(
                (case for case in selected if not case["correct"]),
                key=lambda case: case["baseline"], reverse=True,
            )[:4],
        }
        for name, selected in grouped.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    began = monotonic()
    _, recipe, catalog, _, _, profile = load_reference("cpu")
    if catalog.version != config["catalog"] or not profile or profile.identifier != config["profile_id"]:
        raise ValueError("The live reference has changed since registering this evidence audit")
    evidence = AccessoryEvidence(catalog, terms)
    cases = registered_cases(config, profile, catalog, recipe, (ROOT / config["prompt"]).read_text(), evidence)
    cohorts = {case["cohort"] for case in cases}
    report = {cohort: measure([case for case in cases if case["cohort"] == cohort]) for cohort in sorted(cohorts)}
    output = FOLDER / f"{config['id']}.json"
    write_json(output, {"catalog": catalog.version, "profile_id": profile.identifier,
                        "accessory_families": sum(bool(labels) for labels in evidence.hosts.values()),
                        "cohorts": report, "overall": measure(cases), "cases": len(cases),
                        "trace": persist(output.with_suffix(".jsonl.gz"), cases),
                        "new_model_forwards": 0, "seconds": monotonic() - began})
    update_current(phase="Audited catalogued accessory host context on disjoint calibration inputs",
                   hill_metrics={"issued decisions": len(cases),
                                 "signals observed": sum(any(case["features"]) for case in cases)}, device="cpu",
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)})


if __name__ == "__main__":
    main()
