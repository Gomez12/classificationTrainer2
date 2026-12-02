"""Measure accelerator throughput on frozen cases with durable replay checkpoints."""

import argparse
import json
import os
from pathlib import Path
from time import monotonic

from baseline import summarize
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_confidence_fit import rows
from hill_confidence_measure import load_reference
from hill_model import assert_inputs, bounded_stop
from hill_preview_acceleration import comparisons
from hill_preview_device_compare import DevicePreview, require_device
from teacher import FOLDER, PROGRESS, update_current


def interleave_reviews(cases):
    exact = [row for row in cases if row["expected"]]
    controls = [row for row in cases if not row["expected"]]
    if not controls:
        yield from exact
        return
    for index, control in enumerate(controls):
        start = index * len(exact) // len(controls)
        stop = (index + 1) * len(exact) // len(controls)
        yield from exact[start:stop]
        yield control


def scores(classifier, cases, scope, stop, trace, device, starting_count=0):
    measured = []
    for case in cases:
        if monotonic() >= stop:
            break
        row = classifier.measure(case)
        if (row["confidence"] is not None) != (row["status"] == "classified"):
            raise ValueError("The preview returned confidence on the wrong decision status")
        measured.append(row)
        trace.write(json.dumps({"scope": scope, "result": row}, ensure_ascii=False, allow_nan=False) + "\n")
        trace.flush()
        count = starting_count + len(measured)
        if count % 40 == 0:
            update_current(phase=f"Scored {count} frozen cases on {device}", device=device,
                           hill_metrics={"measured cases": count})
    return measured


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    config = read_json(parser.parse_args().config)
    started = monotonic()
    assert_inputs(config)
    progress = read_json(PROGRESS)
    stop = bounded_stop(started, config, progress, reserve=25)
    os.environ.setdefault("HF_MODULES_CACHE", str(ROOT / ".artifacts/ezbaseclassification/web-test/transformers-modules"))
    os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
    import torch

    device = config["accelerator"]
    require_device(torch, device)
    reference = load_reference("cpu")
    _, recipe, catalog, _, _, profile = reference
    if (catalog.version != config["catalog"] or profile is None or profile.identifier != config["confidence_profile"]
            or recipe["checkpoint"] != config["adapter"]):
        raise ValueError("The preview no longer matches the frozen CPU configuration")
    baseline = read_json(ROOT / config["parity_receipt"]["path"])
    if baseline["catalog"] != catalog.version or baseline["confidence_profile"] != profile.identifier:
        raise ValueError("The CPU parity receipt uses a different preview")
    locked = {row["id"]: row for row in rows(baseline["panel"])}
    cpu = {row["id"]: row for row in rows(baseline["accepted"])}
    parity = [locked[key] for key in config["parity_case_ids"]]
    historical = list(interleave_reviews(rows(config["panel"])))
    if set(row["group"] for row in parity) & set(row["group"] for row in historical):
        raise ValueError("The parity and historical scopes share product families")

    classifier = DevicePreview(reference, device)
    if classifier.base_reference != progress["model"]:
        raise ValueError("The replay loaded a different base model")
    classifier.warm()
    warm = monotonic()
    output = FOLDER / f"{config['id']}.json"
    detail = output.with_name(output.stem + "-checkpoint.jsonl")
    new = []
    with detail.open("x", encoding="utf-8") as trace:
        paired = scores(classifier, parity, "signed-cpu-parity", stop, trace, device)
        compared, changes = comparisons(paired, cpu)
        passed = len(parity) == len(paired) and not any(compared.get(f"changed_{key}") for key in (
            "status", "prediction", "reason",
        ))
        if passed:
            new = scores(classifier, historical, "historical-replay", stop, trace, device, len(paired))
    warm_seconds = monotonic() - warm
    total = len(paired) + len(new)
    report = {
        "catalog": catalog.version, "confidence_profile": profile.identifier, "backend": device,
        "panel": config["panel"], "parity_receipt": config["parity_receipt"],
        "parity_target": len(parity), "paired": compared, "parity_decisions_match": passed, "parity_changes": changes,
        "historical_target": len(historical), "historical_complete": len(new) == len(historical),
        "historical_metrics": summarize(new), "scored_records": total,
        "checkpoint": {"path": detail.relative_to(ROOT).as_posix(), "sha256": digest(detail)},
        "accepted": persist(output.with_suffix(".jsonl.gz"), new),
        "startup_seconds": warm - started, "warm_scoring_seconds": warm_seconds,
        "warm_cases_per_minute": total * 60 / warm_seconds if warm_seconds else 0,
        "seconds_through_scoring": monotonic() - started,
    }
    write_json(output, report)
    update_current(phase=f"Recorded {total} frozen model decisions on {device}",
                   hill_metrics={"paired cases": len(paired), "historical cases": len(new),
                                 "parity decisions match": passed, "cases per minute when loaded": report["warm_cases_per_minute"]},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device=device)


if __name__ == "__main__":
    main()
