"""Summarize high-confidence errors on matched, previously scored CPU inputs."""

import argparse
from collections import Counter
from pathlib import Path
from time import monotonic

from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_confidence_fit import rows
from hill_confidence_output_parity import RecordedChoices, compare
from hill_model import assert_inputs
from tasks.ezbaseclassification.deliverables.Cliscript.classify import ReferenceClassifier, load_reference
from teacher import FOLDER, update_current

from runtime.ingest import Product


THRESHOLDS = (0.5, 0.8, 0.9, 0.95)


def summarize(issued):
    summary = {}
    for threshold in THRESHOLDS:
        retained = [record for record in issued if record["confidence"] >= threshold]
        correct = sum(record["correct"] for record in retained)
        summary[str(threshold)] = {
            "issued": len(retained),
            "exact": correct,
            "wrong": len(retained) - correct,
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    began = monotonic()
    meta, recipe, catalog, adapter, typed, profile = load_reference("cpu")
    if profile is None or profile.identifier != config["profile_id"]:
        raise ValueError("The active calibration profile changed")
    classifier = ReferenceClassifier(meta, recipe, catalog, adapter, typed, profile, "cpu")
    recorder = RecordedChoices(classifier.base_reference, recipe)
    classifier.model = recorder
    groups, measurements = set(), {}
    compared = 0
    for name, receipt in config["cohorts"].items():
        report = read_json(ROOT / receipt)
        outcomes = {row["id"]: row for row in rows(report["accepted"])}
        issued, statuses = [], Counter()
        for row in rows(report["panel"]):
            recorded = outcomes[row["id"]]
            recorder.recorded = recorded
            product = Product(row.get("source", "<replayed article>"), row.get("location", row["id"]),
                              row.get("product_id", row["id"]), row.get("supplier_id"), row["evidence"],
                              row["language"], row.get("reason"))
            status, probability, _ = compare(classifier, product, recorded, profile, compared)
            compared += 1
            groups.add(row["group"])
            statuses[status] += 1
            if status == "classified":
                issued.append({
                    "id": row["id"], "kind": row.get("kind"), "group": row["group"],
                    "confidence": probability, "correct": row["expected"] == recorded["prediction"],
                    "expected": row["expected"], "issued": recorded["prediction"],
                })
        errors = sorted((row for row in issued if not row["correct"]),
                        key=lambda row: row["confidence"], reverse=True)
        measurements[name] = {
            "statuses": statuses,
            "exact": sum(row["correct"] for row in issued),
            "thresholds": summarize(issued),
            "highest_errors": errors[:3],
        }
    result = {
        "profile": profile.identifier, "catalog": catalog.version, "groups": len(groups),
        "case_pairs": compared, "new_model_forwards": 0, "cohorts": measurements,
        "seconds": monotonic() - began,
    }
    output = FOLDER / f"{config['id']}.json"
    write_json(output, result)
    update_current(phase="Measured the active confidence tail on separate input cohorts",
                   hill_metrics={"paired decisions": compared, "new model forwards": 0},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
