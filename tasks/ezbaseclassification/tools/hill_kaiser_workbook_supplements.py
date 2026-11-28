"""Measure whether two KAISER workbook fields reproduce catalog description details."""

import argparse
from collections import Counter
from pathlib import Path
import sys
from time import monotonic
from unittest.mock import patch

from breadth_retrieval import normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_compare_supplier_downloads import captions
from hill_model import assert_inputs
from hill_reviewed_pdf_products import fold
from teacher import FOLDER, RELEASE, update_current


def text_fields(evidence, prefix):
    return tuple(field.removeprefix(prefix) for field in evidence.split(" | ") if field.startswith(prefix))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    sys.path.insert(0, str(RELEASE))
    from tasks.ezbaseclassification.deliverables.agenttrained.runtime import downloaded_supplier

    source = {row["product_id"]: row for row in normalized_rows(config["paired_records"])}
    workbook = ROOT / config["workbook"]
    counts = Counter()
    option_fields = {"zusatz1": "Description", "zusatz2": "Description"}

    def compared():
        with patch.dict(downloaded_supplier.TEXT_HEADERS, option_fields):
            for product in downloaded_supplier.records_for(workbook, {}):
                expected = source[product.product_id]
                if product.location != expected["workbook_location"]:
                    raise ValueError("A matched workbook row changed position")
                if captions(product.evidence) != captions(expected["workbook_evidence"]):
                    raise ValueError("The workbook supplement changed the verified article name")
                details = text_fields(product.evidence, "Description: ")
                joined = fold(expected["catalog_evidence"])
                matched = tuple(item for item in details if fold(item) in joined)
                counts["matched identities"] += 1
                counts["workbook supplement present"] += bool(details)
                counts["any literal supplement in XML"] += bool(matched)
                counts["all literal supplements in XML"] += bool(details) and len(details) == len(matched)
                counts["supplement fields extracted"] += len(details)
                counts["supplement fields corroborated in XML"] += len(matched)
                yield {**expected, "supplemented_workbook_evidence": product.evidence,
                       "corroborated_workbook_supplements": matched}

    panel = persist(FOLDER / f"{config['id']}-unlabeled-product-context.jsonl.gz", compared())
    if panel["records"] != len(source):
        raise ValueError("The compared workbook evidence has a different product inventory")
    path = FOLDER / f"{config['id']}.json"
    write_json(path, {"counts": counts, "workbook": config["workbook"], "paired_records": panel,
                      "training_eligible": False, "scope": "Workbook descriptions corroborated as literal source text",
                      "seconds": monotonic() - started})
    update_current(phase=f"Audited two workbook description fields on {panel['records']:,} KAISER entries",
                   hill_metrics=dict(counts), provenance={"path": path.relative_to(ROOT).as_posix(),
                                                          "sha256": digest(path)}, device="cpu")


if __name__ == "__main__":
    main()
