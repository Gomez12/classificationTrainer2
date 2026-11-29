"""Audit how supplier fields distinguish a sold item from surrounding references."""

import argparse
from pathlib import Path
import re
from time import monotonic

from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from golden_input_scope import CaptionIndex
from hill_confidence_compatibility_audit import COMPATIBILITY_PHRASES, evidence_roles
from hill_confidence_family_calibration import registered_cases
from hill_confidence_fit import metrics
from hill_confidence_sold_subject_features import FEATURES as SUBJECT_SIGNALS, SoldSubjectEvidence
from hill_model import assert_inputs
from tasks.ezbaseclassification.deliverables.Cliscript.classify import load_reference, terms
from teacher import FOLDER, update_current


SPECIFICATION_FIELD = re.compile(r"specification(?:header|\s+[0-9]+)?", re.I)
SIGNALS = (
    "specification_matches_selected",
    "specification_matches_a_different_path",
    "selected_specification_match_without_primary_caption",
    "contrary_specification_with_selected_primary_caption",
)


class SpecificationEvidence:
    def __init__(self, catalog):
        self.captions = CaptionIndex(catalog)

    def match(self, value):
        if hit := self.captions.match("Name: " + value):
            return hit[0]
        return None

    def measure(self, original, recovered, leaf):
        matches = set()
        for part in original.split(" | "):
            field, separator, value = part.partition(": ")
            if separator and SPECIFICATION_FIELD.fullmatch(field):
                sold_evidence = COMPATIBILITY_PHRASES.split(value, maxsplit=1)[0]
                if match := self.match(sold_evidence):
                    matches.add(match)
        if len(matches) != 1:
            return (0.0,) * len(SIGNALS)
        matched, = matches
        product, _ = evidence_roles(recovered)
        primary_matches = {self.match(value) for value in product}
        selected = leaf == matched
        return (float(selected), float(not selected),
                float(selected and leaf not in primary_matches), float(not selected and leaf in primary_matches))


def group_report(cases, signals):
    report = {}
    for index, signal in enumerate(signals):
        selected = [case for case in cases if case["features"][index]]
        report[signal] = {
            **metrics(selected, [case["baseline"] for case in selected]),
            "errors": sorted((case for case in selected if not case["correct"]),
                             key=lambda case: case["baseline"], reverse=True)[:4],
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    started = monotonic()
    _, recipe, catalog, _, _, profile = load_reference("cpu")
    if profile is None or profile.identifier != config["profile_id"] or catalog.version != config["catalog"]:
        raise ValueError("The registered CPU confidence or catalog differs from the current preview")
    if config.get("evidence_view") == "sold_subject":
        evidence, signals = SoldSubjectEvidence(catalog, terms), SUBJECT_SIGNALS
    else:
        evidence, signals = SpecificationEvidence(catalog), SIGNALS
    cases = registered_cases(config, profile, catalog, recipe, (ROOT / config["prompt"]).read_text(), evidence)
    output = FOLDER / f"{config['id']}.json"
    cohorts = {case["cohort"] for case in cases}
    write_json(output, {
        "catalog": catalog.version, "profile": profile.identifier, "cases": len(cases),
        "overall": group_report(cases, signals),
        "cohorts": {scope: group_report([case for case in cases if case["cohort"] == scope], signals)
                    for scope in sorted(cohorts)},
        "trace": persist(output.with_suffix(".jsonl.gz"), cases),
        "new_model_forwards": 0, "seconds": monotonic() - started,
    })
    update_current(phase="Measured supplier field roles on archived score tables",
                   hill_metrics={"issued records replayed": len(cases),
                                 "supplier evidence signal": sum(any(case["features"]) for case in cases)},
                   device="cpu", provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)})


if __name__ == "__main__":
    main()
