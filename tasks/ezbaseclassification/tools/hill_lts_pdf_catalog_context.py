"""Join verified LTS printed prices to BMEcat article descriptions by exact identity."""

import argparse
from collections import Counter
from pathlib import Path
from time import monotonic

from breadth_retrieval import normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_compare_supplier_downloads import captions
from hill_model import assert_inputs
from hill_reviewed_pdf_products import fold
from teacher import FOLDER, update_current


def context_rows(config, counts):
    workbook = {}
    for row in normalized_rows(config["structured_pairs"]):
        if row["source"] != config["price_edition"]:
            continue
        key = row["product_id"]
        if key in workbook:
            raise ValueError("A shared identity occurs twice in the exact LTS price-workbook ledger")
        workbook[key] = row
    seen = set()
    for row in normalized_rows(config["printed_pairs"]):
        key = row["product_id"]
        if key in seen:
            raise ValueError("A printed article identity is repeated")
        seen.add(key)
        counts["verified printed and workbook IDs"] += 1
        structured = workbook.get(key)
        if not structured:
            counts["absent from structured cross-format join"] += 1
            continue
        published = captions(structured["source_evidence"])
        if len(published) != 1:
            counts["unresolved price workbook title fields"] += 1
            continue
        if fold(published[0]) != fold(row["title"]):
            counts["printed title differs from the registered price row"] += 1
            continue
        available = structured["reference_evidence"]
        counts["three-way verified IDs and printed titles"] += 1
        counts["BMEcat added distinct product evidence"] += available != structured["source_evidence"]
        counts["BMEcat supplied dedicated description"] += any(
            field.startswith("Description: ") for field in available.split(" | "))
        yield {"source": config["source_edition"], "product_id": key, "source_filename": row["source"],
               "source_location": row["locator"], "reference_location": structured["reference_location"],
               "workbook_location": structured["source_location"], "language": row["language"],
               "source_evidence": f"Name: {row['title']}", "reference_evidence": available,
               "origin": "Printed title verified against the price workbook and exact structured article identifier"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    counts = Counter()
    panel = persist(FOLDER / f"{config['id']}.jsonl.gz", context_rows(config, counts))
    if not panel["records"] or panel["records"] != counts["three-way verified IDs and printed titles"]:
        raise ValueError("There are no corroborated printed article and catalog pairs")
    report = FOLDER / f"{config['id']}.json"
    write_json(report, {"matched_records": panel, "counts": counts, "source_edition": config["source_edition"],
                        "training_eligible": False, "seconds": monotonic() - started})
    update_current(phase=f"Verified {panel['records']:,} printed LTS article identities with structured descriptions",
                   hill_metrics=dict(counts), provenance={"path": report.relative_to(ROOT).as_posix(),
                                                        "sha256": digest(report)}, device="cpu")


if __name__ == "__main__":
    main()
