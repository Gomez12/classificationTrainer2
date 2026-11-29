"""Check the normal CPU preview file reader against the reviewed download inventory."""

import argparse
from collections import Counter
from contextlib import closing
from hashlib import sha256
from itertools import islice
from pathlib import Path
from time import monotonic

from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_model import assert_inputs, bounded_stop
from tasks.ezbaseclassification.deliverables.Cliscript.classify import iter_file_products as active_reader, terms
from teacher import FOLDER, INPUT, PROGRESS, update_current


def measure(reader, path, stop, sample_limit=None):
    counts, reasons, fingerprints = Counter(), Counter(), sha256()
    with closing(reader(path, path.suffix.lower())) as stream:
        for row in islice(stream, sample_limit):
            if monotonic() >= stop:
                raise TimeoutError("The preview ingestion scan did not reach the registered reporting boundary")
            counts["emitted"] += 1
            if row.reason:
                reasons[row.reason] += 1
            if row.product_id is not None:
                counts["identified"] += 1
                counts["usable_evidence"] += bool(terms(row.evidence))
                counts["mapped_description"] += (
                    row.evidence.startswith(("Name: ", "Description: "))
                    or any(field in row.evidence for field in (" | Name: ", " | Description: "))
                )
            fingerprints.update(repr((row.product_id, row.supplier_id, row.language, row.evidence, row.reason)).encode())
            fingerprints.update(b"\n")
    return {**dict(counts), "failure_reasons": reasons, "normalized_sha256": fingerprints.hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    began = monotonic()
    progress = read_json(PROGRESS)
    stop = bounded_stop(began, config, progress, reserve=30)
    profile = read_json(ROOT / config["download_inventory"])
    reader = active_reader
    if config.get("candidate_reader"):
        from tasks.ezbaseclassification.deliverables.agenttrained.runtime.preview_input import iter_file_products

        reader = iter_file_products
    reports, native = {}, {}
    for relative, known in profile["files"].items():
        path = (INPUT / relative).resolve()
        if not path.is_relative_to(INPUT) or digest(path) != known["sha256"]:
            raise ValueError("The download reader is being compared on a different input")
        measured = measure(reader, path, stop)
        reports[relative] = {
            "format": known["format"], "reference_articles": known["articles"],
            "reference_identified": known["identified"], "reference_evidence": known.get("description available", 0),
            **measured,
        }
        if len(reports) % 10 == 0:
            update_current(phase=f"Checked the actual CLI reader on {len(reports)} supplier downloads",
                           hill_metrics={"files checked": len(reports)}, device="cpu")
    for relative in config["original_samples"]:
        path = (INPUT / relative).resolve()
        if not path.is_relative_to(INPUT):
            raise ValueError("An original supplier input is outside its workspace")
        native[relative] = measure(reader, path, stop, sample_limit=8)
    totals = Counter()
    for entry in reports.values():
        totals["reference_articles"] += entry["reference_articles"] or 0
        totals["reference_identified"] += entry["reference_identified"]
        totals["preview_identified"] += entry.get("identified", 0)
        totals["preview_usable"] += entry.get("usable_evidence", 0)
        totals["preview_mapped_descriptions"] += entry.get("mapped_description", 0)
        totals["reference_mapped_descriptions"] += entry["reference_evidence"]
        totals["files_with_identification_loss"] += entry.get("identified", 0) < entry["reference_identified"]
        totals["files_without_source_articles"] += not entry["reference_articles"]
    output = FOLDER / f"{config['id']}.json"
    report = {"reader": "candidate" if config.get("candidate_reader") else "active CLI",
              "download_files": len(reports), "files": reports, "original_layout_samples": native,
              "totals": totals, "new_model_forwards": 0, "seconds": monotonic() - began}
    write_json(output, report)
    update_current(phase="Measured which real download records reach the live preview file reader",
                   hill_metrics={"files checked": len(reports), **totals},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
