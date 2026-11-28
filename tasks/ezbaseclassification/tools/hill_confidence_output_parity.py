"""Replay matched CPU decisions and verify that confidence is the sole JSON change."""

import argparse
from collections import Counter
from pathlib import Path
from statistics import median
from time import monotonic

from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_confidence_archive import reference_key
from hill_confidence_fit import rows
from hill_model import assert_inputs
from tasks.ezbaseclassification.deliverables.Cliscript.classify import ReferenceClassifier, load_reference
from teacher import FOLDER, update_current

from runtime.ingest import Product


class RecordedChoices:
    def __init__(self, reference, recipe):
        self.reference = reference
        self.recipe = recipe
        self.cases = 0

    def choose(self, messages, count):
        self.cases += 1
        recorded = self.recorded
        key = reference_key(self.reference["revision"], self.recipe["checkpoint"]["files"],
                            messages, recorded["menu"], self.recipe["rank_margins"])
        if key != recorded["reference_key"] or count != len(recorded["menu"]):
            raise ValueError("Current recipe and product evidence differ from the archived forward pass")
        return recorded["scores"], 0.0


def compare(classifier, product, recorded, profile, ordinal):
    outputs, seconds = {}, {}
    for enabled in (bool(ordinal % 2), not bool(ordinal % 2)):
        classifier.calibration = profile if enabled else None
        start = monotonic()
        outputs[enabled] = classifier.classify(product)
        seconds[enabled] = monotonic() - start
    active, base = outputs[True], outputs[False]
    choice = active["Classification"][0]
    value = choice["Confidence"]
    status = choice["Status"]
    detail = choice["EzBaseClassification"]
    leaf = "/".join(detail[f"Classification{level}Id"] for level in range(1, 5)) if detail else None
    if leaf != recorded["prediction"] or status != recorded["status"] or choice["Reason"] != recorded["reason"]:
        raise ValueError("The current preview no longer reproduces its frozen decision")
    if status == "classified" and (type(value) not in (int, float) or not 0 <= value <= 1):
        raise ValueError("An issued decision lacks a schema-valid estimate")
    if status != "classified" and value is not None:
        raise ValueError("A review or error output received a classification probability")
    choice["Confidence"] = None
    if active != base:
        raise ValueError("Adding a confidence value changed another JSON field")
    return status, value, seconds[True] - seconds[False]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    began = monotonic()
    meta, recipe, catalog, adapter, typed, profile = load_reference("cpu")
    if profile is None or profile.identifier != config["profile_id"]:
        raise ValueError("The active preview confidence profile differs from the recorded recipe")
    classifier = ReferenceClassifier(meta, recipe, catalog, adapter, typed, profile, "cpu")
    recorder = RecordedChoices(classifier.base_reference, recipe)
    classifier.model = recorder
    by_panel, timings = {}, []
    groups = set()
    expected_probabilities = ({row["id"]: row["projection"] for row in rows(config["projection_trace"])}
                              if config.get("projection_trace") else {})
    checked_probabilities = set()
    for name, receipt in config["cohorts"].items():
        report = read_json(ROOT / receipt)
        outcomes = {row["id"]: row for row in rows(report["accepted"])}
        counts = Counter()
        for row in rows(report["panel"]):
            recorded = outcomes[row["id"]]
            recorder.recorded = recorded
            product = Product(row.get("source", "<replayed article>"), row.get("location", row["id"]),
                              row.get("product_id", row["id"]), row.get("supplier_id"), row["evidence"],
                              row["language"], row.get("reason"))
            status, value, delta = compare(classifier, product, recorded, profile, len(timings))
            if row["id"] in expected_probabilities:
                if value != expected_probabilities[row["id"]]:
                    raise ValueError("The live probability differs from the confirmed supplier text calculation")
                checked_probabilities.add(row["id"])
            counts[status] += 1
            timings.append(delta)
            groups.add(row["group"])
        by_panel[name] = counts
    if checked_probabilities != expected_probabilities.keys():
        raise ValueError("A confirmed projected probability did not reach the runtime contract audit")
    output = FOLDER / f"{config['id']}.json"
    result = {"case_groups": len(groups), "profile": profile.identifier, "panels": by_panel,
              "pairs": len(timings), "replayed_choices": recorder.cases, "new_model_forwards": 0,
              "projected_probabilities_matched": len(checked_probabilities),
              "median_added_milliseconds": 1000 * median(timings), "seconds": monotonic() - began}
    write_json(output, result)
    update_current(phase="Replayed identical decisions with and without calibration",
                   hill_metrics={"identical JSON decisions": len(timings), "new model forwards": 0},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
