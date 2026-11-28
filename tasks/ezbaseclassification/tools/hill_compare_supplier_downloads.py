"""Check article identity and descriptive agreement in two supplier exports."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys
from time import monotonic

from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_model import assert_inputs
from hill_reviewed_pdf_products import fold
from teacher import FOLDER, RELEASE, update_current


def captions(evidence):
    return tuple(field.removeprefix("Name: ") for field in evidence.split(" | ") if field.startswith("Name: "))


def workbook_groups(path, reader, metadata):
    items = defaultdict(list)
    counts = Counter()
    for product in reader(path, metadata):
        counts["source rows"] += 1
        if product.product_id and not product.reason:
            items[product.product_id].append(product)
        else:
            counts["unidentified"] += 1
    counts["unique identifiers"] = len(items)
    counts["ids on repeated rows"] = sum(len(records) > 1 for records in items.values())
    return items, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    sys.path.insert(0, str(RELEASE))
    from tasks.ezbaseclassification.deliverables.agenttrained.runtime.downloaded_supplier import records_for

    workbook, catalog_file = (ROOT / config[key] for key in ("workbook", "bmecat"))
    workbook_metadata, catalog_metadata = {}, {}
    left, left_counts = workbook_groups(workbook, records_for, workbook_metadata)
    right, right_counts = workbook_groups(catalog_file, records_for, catalog_metadata)
    if not fold(catalog_metadata.get("supplier", "")).startswith(fold(config["supplier"])):
        raise ValueError("The supplier catalog belongs to a different verified manufacturer")
    shared = left.keys() & right.keys()
    agreements = Counter()
    evidence = []
    for identity in sorted(shared):
        if len(left[identity]) != 1 or len(right[identity]) != 1:
            agreements["ambiguous source rows"] += 1
            continue
        a, = left[identity]
        b, = right[identity]
        a_names, b_names = captions(a.evidence), captions(b.evidence)
        if not a_names or not b_names:
            status = "missing title"
        else:
            status = "same title" if tuple(map(fold, a_names)) == tuple(map(fold, b_names)) else "different title"
        agreements[status] += 1
        evidence.append({"product_id": identity, "workbook_location": a.location, "catalog_location": b.location,
                         "workbook_evidence": a.evidence, "catalog_evidence": b.evidence,
                         "declared_catalog_language": b.language, "title_agreement": status, "label_status": "unreviewed"})
    archive = persist(FOLDER / f"{config['id']}-matched-articles.jsonl.gz", evidence)
    path = FOLDER / f"{config['id']}.json"
    write_json(path, {"supplier": catalog_metadata["supplier"], "records": {"workbook": left_counts, "bmecat": right_counts},
                      "exact_ids_in_both_formats": len(shared), "title_agreements": agreements,
                      "only_in_workbook": len(left.keys() - right.keys()), "only_in_bmecat": len(right.keys() - left.keys()),
                      "paired_source_records": archive, "training_eligible": False, "seconds": monotonic() - started})
    update_current(phase=f"Corroborated {len(shared):,} exact article identifiers across both supplier formats",
                   hill_metrics=dict(agreements), provenance={"path": path.relative_to(ROOT).as_posix(),
                                                              "sha256": digest(path)}, device="cpu")


if __name__ == "__main__":
    main()
