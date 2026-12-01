"""Verify the integrated review shortlist on the original WD-40 upload input."""

import argparse
from collections import Counter
from math import isclose
from pathlib import Path
from time import monotonic

from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_model import assert_inputs, bounded_stop
from hill_review_suggestions_intake import suggestions
from hill_review_suggestions_tail import keep_candidates
from tasks.ezbaseclassification.deliverables.Cliscript.classify import (
    ReferenceClassifier, iter_file_products, load_reference,
)
from teacher import FOLDER, PROGRESS, update_current


def comparable(original, current):
    return len(original) == len(current) and all(
        before["path"] == after["path"] and isclose(before["score"], after["score"], abs_tol=1e-7)
        for before, after in zip(original, current, strict=True)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    started = monotonic()
    progress = read_json(PROGRESS)
    stop = bounded_stop(started, config, progress, reserve=30)
    reference = ReferenceClassifier(*load_reference(), "cpu")
    if (reference.catalog.version != config["catalog"] or reference.base_reference != progress["model"]
            or reference.calibration is None or reference.calibration.identifier != config["confidence_profile"]):
        raise ValueError("The live verification requires the selected CPU preview and calibrated primary decisions")
    prior = read_json(ROOT / config["baseline"]["path"])["records"]
    before = {row["id"]: row for row in prior}
    compared = read_json(ROOT / config["comparison"]["path"])["cohorts"]["wd40"]["records"]
    trusted = {row["id"]: row for row in compared}
    source = ROOT / config["source"]
    products = {item.product_id: item for item in iter_file_products(source, source.suffix)}
    order = [*trusted, *(key for key in products if key not in trusted)]
    measured = []
    for key in order:
        if monotonic() >= stop:
            break
        product = products[key]
        original = before[key]
        if product.evidence != original["evidence"] or product.language != original["language"]:
            raise ValueError("The original supplier evidence changed")
        outcome = reference.classify(product)
        primary = outcome["Classification"][0]
        options = suggestions(outcome)
        if (primary["Status"] != original["status"] or primary["Reason"] != original["reason"]
                or key in trusted and primary != trusted[key]["primary"]):
            raise ValueError(f"The primary decision changed: {key}")
        expected = trusted[key]["challenger"] if key in trusted else original["suggestions"]
        expected = keep_candidates(expected, config["tail_policy"])
        if not comparable(expected, options):
            raise ValueError(f"The actual suggestions differ from the frozen comparison: {key}")
        measured.append({"id": key, "group": original["group"], "status": primary["Status"], "reason": primary["Reason"],
                         "prior": original["suggestions"], "current": options})
        if len(measured) % 8 == 0:
            update_current(phase=f"Verified deployed review output on {len(measured)} original WD-40 articles",
                           device="cpu", hill_metrics={"paired cases": len(measured)})
    if not set(trusted) <= {row["id"] for row in measured}:
        raise TimeoutError("The live run did not complete the priority cases")
    seconds = monotonic() - started
    status = Counter(row["status"] for row in measured)
    counts = {"pairs": len(measured), "source_groups": len({row["group"] for row in measured}),
              "unchanged_primary_results_checked_in_full": len(trusted),
              "changed_suggestions": sum(not comparable(row["prior"], row["current"]) for row in measured)}
    path = FOLDER / f"{config['id']}.json"
    write_json(path, {**counts, "status": status, "records": measured, "seconds": seconds,
                      "pairs_per_minute": len(measured) * 60 / seconds,
                      "complete": len(measured) == len(products), "source_articles": len(products)})
    update_current(phase=f"Verified the integrated suggestion rule on {len(measured)} original cases and primary decisions",
                   device="cpu", hill_metrics=counts, provenance={"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)})


if __name__ == "__main__":
    main()
