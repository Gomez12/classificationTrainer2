"""Freeze manually adjudicated real supplier cases before viewing model scores."""

import argparse
from collections import Counter
from pathlib import Path
import sys
from time import monotonic
from unicodedata import normalize

from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_confidence_fit import aliases, rows
from hill_model import assert_inputs
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.catalog_evidence import literal
from teacher import FOLDER, PROGRESS, RELEASE, update_current
from training_evidence_identity import training_evidence_key


def identity(value):
    return normalize("NFC", value.strip()).casefold()


def verify(config, catalog, fingerprints):
    reserved = set(read_json(ROOT / config["protection_registry"])["family_ids"])
    held_out = set(config.get("reserved_evaluation_families", ()))
    if held_out and (config["purpose"] != "independent_source_role_confirmation" or held_out - reserved):
        raise ValueError("Reserved families may enter only a registered source-role confirmation")
    excluded = {("family", group) for group in reserved - held_out}
    evidence_keys = set()
    for descriptor in config["excluded_panels"]:
        for row in rows(descriptor):
            excluded.update(aliases(row))
            evidence_keys.add(training_evidence_key(row))
    available = {row["id"]: row for panel in config["proposals"] for row in rows(panel)}
    for review in config["reviewed"]:
        row = available[review["id"]]
        expected = review["expected"]
        group = expected.rpartition("/")[0] if expected else review["review_group"]
        if expected and (expected not in catalog.nodes or expected.count("/") != 3):
            raise ValueError(f"Reviewed outcome is not a current catalog leaf: {expected}")
        if row["source_sha256"] != fingerprints[f"DirtyInputData/{row['source']}"]:
            raise ValueError("Adjudication source fingerprint changed")
        if row["reason"] or not review["rationale"] or not literal(review["evidence_cue"]):
            raise ValueError("Review needs usable supplier evidence and rationale")
        if literal(review["evidence_cue"]) not in literal(row["evidence"]):
            raise ValueError("The adjudicated sold-item cue was lost")
        adjudicated = {**row, "expected": expected, "group": group,
                       "kind": "verified_exact" if expected else "verified_review",
                       "scope_evidence": "real supplier evidence reviewed before calibration scoring",
                       "rationale": review["rationale"], "source_cue": review["evidence_cue"]}
        keys = set(aliases(adjudicated)) | {("product", identity(row["product_id"]))}
        evidence = training_evidence_key(row)
        if keys & excluded or evidence in evidence_keys:
            raise ValueError(f"A protected or already reviewed calibration source was repeated: {row['id']}")
        excluded.update(keys)
        evidence_keys.add(evidence)
        yield adjudicated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog

    catalog = Catalog(ROOT / config["current_catalog"])
    cases = list(verify(config, catalog, read_json(PROGRESS)["input_fingerprints"]))
    output = FOLDER / f"{config['id']}.json"
    report = {
        "purpose": config["purpose"], "model_training_eligible": False, "catalog": catalog.version,
        "calibration_training_eligible": config["purpose"] == "confidence_calibration_training",
        "panel": persist(output.with_suffix(".jsonl.gz"), cases), "groups": len({row["group"] for row in cases}),
        "verified_exact_families": sum(bool(row["expected"]) for row in cases),
        "exact_offered": sum(row["expected"] in row["menu"] for row in cases),
        "sources": Counter(row["source"] for row in cases), "languages": Counter(row["language"] for row in cases),
        "formats": Counter(row["format"] for row in cases), "statuses": Counter(row["kind"] for row in cases),
        "seconds": monotonic() - started,
    }
    if held_out := config.get("reserved_evaluation_families"):
        report["previously_reserved_evaluation_families"] = held_out
    write_json(output, report)
    update_current(phase=f"Froze {len(cases)} directly reviewed supplier products before scoring",
                   hill_metrics={"real calibration groups": report["groups"], "exact offered": report["exact_offered"]},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
