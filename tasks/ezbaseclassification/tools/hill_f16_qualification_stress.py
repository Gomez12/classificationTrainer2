"""Check catalog-shaped review recovery on fixed contradictory evidence."""

import argparse
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from time import monotonic

from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_confidence_fit import rows
from hill_evaluate import paired_measures
from hill_model import assert_inputs, bounded_stop
from hill_qualified_f16_replay import guarded_top_choice
from hill_reviewed_supplier_measure import load_classifier, measure_reference
from hill_teacher_archive_replay import metrics
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.assortment_fields import AssortmentFields
from teacher import FOLDER, PROGRESS, update_current

from runtime.product_names import DESCRIPTION_FIELDS, TITLE_FIELDS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    begun = monotonic()
    progress = read_json(PROGRESS)
    stop = bounded_stop(begun, config, progress, reserve=30)
    classifier, device = load_classifier(config, progress)
    matcher = AssortmentFields(classifier.catalog, TITLE_FIELDS, DESCRIPTION_FIELDS)
    cases = rows(config["panel"])
    measured = []
    with ExitStack() as resources:
        classifier.warm()
        resources.callback(classifier.model.close)
        for case in cases:
            if monotonic() >= stop:
                raise TimeoutError("The fixed evidence-conflict panel did not finish")
            before, _ = measure_reference(classifier, case, {})
            after = {**before, "prediction": guarded_top_choice(case["evidence"], before, matcher)}
            measured.append({"id": case["id"], "baseline": before, "guarded": after})
            if len(measured) % 25 == 0:
                update_current(phase=f"Scored {len(measured)} of {len(cases)} material-evidence controls",
                               device=device, hill_metrics={"paired cases": len(measured)})
    output = FOLDER / f"{config['id']}.json"
    seconds = monotonic() - begun
    arms = ("baseline", "guarded")
    scores = {key: metrics([row[key] for row in measured]) for key in arms}
    pairs = paired_measures((row["baseline"], row["guarded"]) for row in measured)
    changed = Counter(case["fixture_language"] for case, row in zip(cases, measured, strict=True)
                      if row["baseline"]["prediction"] != row["guarded"]["prediction"])
    report = {"backend": device, "cases": len(measured), "scores": scores, "paired": pairs,
              "changes_by_language": changed, "seconds": seconds, "pairs_per_minute": len(measured) * 60 / seconds,
              "panel": config["panel"], "accepted": persist(output.with_suffix(".jsonl.gz"), measured)}
    write_json(output, report)
    update_current(phase=f"Tested qualified recovery on {len(measured)} frozen physical-evidence cases",
                   device=device, scores={"Qualified recovery material stress test": scores},
                   hill_metrics={"paired cases": len(measured), "pairs per minute": report["pairs_per_minute"]},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)})


if __name__ == "__main__":
    main()
