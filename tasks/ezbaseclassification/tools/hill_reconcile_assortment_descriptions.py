"""Match ABB assortment changes to descriptions using both manufacturer SKU and GTIN."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
from itertools import islice
from pathlib import Path
import re
import sys
from time import monotonic
from unittest.mock import patch

from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_downloaded_pdf_article_tables import valid_gtin_13
from hill_model import assert_inputs
from teacher import FOLDER, RELEASE, update_current


def gtin(value):
    code = str(value or "").strip()
    return code if re.fullmatch(r"[0-9]{13}", code) and valid_gtin_13(code) else None


def bme_source(path, reader):
    original = reader.bmecat_record

    def read_product(element, origin, ordinal, metadata):
        product = original(element, origin, ordinal, metadata)
        details = next((child for child in element if reader.name(child) in {"PRODUCT_DETAILS", "ARTICLE_DETAILS"}), ())
        values = defaultdict(set)
        for field in details:
            key = reader.name(field)
            if key == "INTERNATIONAL_PID" and field.get("type", "").casefold() not in {"gtin", "ean"}:
                continue
            value = reader.text(field)
            if value:
                values[key].add(value)
        codes = {gtin(value) for key in ("INTERNATIONAL_PID", "EAN") for value in values[key]} - {None}
        manufacturers = values["MANUFACTURER_NAME"]
        manufacturer = bool(manufacturers) and all(re.match(r"ABB(?:$|[ \-])", value, flags=re.IGNORECASE)
                                                    for value in manufacturers)
        sku = product.product_id
        return product, codes, manufacturer and bool(sku) and values["MANUFACTURER_PID"] == {sku}

    with patch.object(reader, "bmecat_record", read_product):
        yield from reader.bmecat_records(path, {})


def change_rows(path, spreadsheet, header_key):
    fields = ("marke", "bestellnummer", "ean")
    with closing(spreadsheet(path.read_bytes())) as sheets:
        for sheet, rows in sheets:
            rows = iter(rows)
            for position, cells in enumerate(islice(rows, 15), 1):
                headings = list(map(header_key, cells))
                if all(key in headings for key in fields):
                    columns = [headings.index(key) for key in fields]
                    break
            else:
                continue
            for ordinal, cells in enumerate(rows, position + 1):
                values = [str(cells[index] or "").strip() if index < len(cells) else "" for index in columns]
                if any(values):
                    yield f"{sheet}:{ordinal}", *values


def reconcile(rows, catalog):
    counts = Counter()
    matched = {}
    mismatches = []
    for location, brand, sku, raw_gtin in rows:
        counts["change rows"] += 1
        if brand.casefold() != "abb":
            counts["other manufacturer"] += 1
            continue
        counts["ABB change rows"] += 1
        code = gtin(raw_gtin)
        if not sku or not code:
            counts["ABB missing valid SKU and GTIN pair"] += 1
            continue
        sources = catalog.get(sku)
        if not sources:
            counts["ABB SKU absent from matched manufacturer catalog"] += 1
            continue
        source = sources.get(code)
        if source is None:
            outcome = "ABB SKU with multiple source descriptions" if code in sources else "ABB SKU with a different catalog GTIN"
            counts[outcome] += 1
            if len(mismatches) < 12:
                mismatches.append({"location": location, "product_id": sku, "reason": outcome})
            continue
        counts["matched rows"] += 1
        item = matched.setdefault((sku, code), {"product_id": sku, "manufacturer": brand, "gtin": code,
                                  "catalog_evidence": source.evidence, "catalog_location": source.location,
                                  "change_locations": [], "label_status": "unreviewed"})
        item["change_locations"].append(location)
    return counts, list(matched.values()), mismatches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    sys.path.insert(0, str(RELEASE))
    from runtime.archives import spreadsheet
    from tasks.ezbaseclassification.deliverables.agenttrained.runtime import downloaded_supplier

    catalog = defaultdict(dict)
    source_counts = Counter()
    for product, codes, same_manufacturer in bme_source(ROOT / config["bmecat"], downloaded_supplier):
        source_counts["source catalog products"] += 1
        if not same_manufacturer or len(codes) != 1 or not product.evidence.startswith(("Name: ", "Description: ")):
            source_counts["source catalog products missing corroborated identity or description"] += 1
            continue
        code, = codes
        records = catalog[product.product_id]
        previous = records.setdefault(code, product)
        if previous is not None and previous.evidence != product.evidence:
            records[code] = None
    rows = change_rows(ROOT / config["workbook"], spreadsheet, downloaded_supplier.header_key)
    counts, matches, mismatches = reconcile(rows, catalog)
    target = FOLDER / f"{config['id']}.json"
    evidence = persist(FOLDER / f"{config['id']}-unlabeled-matched-articles.jsonl.gz", matches)
    write_json(target, {"counts": dict(source_counts + counts), "unique_matching_articles": len(matches),
                        "source_identities": len(catalog), "matched_articles": evidence,
                        "different_identity_examples": mismatches, "training_eligible": False,
                        "scope": "Current item GTIN and exact ABB manufacturer SKU agree in both sources",
                        "seconds": monotonic() - started})
    update_current(phase=f"Matched descriptions for {len(matches):,} distinct ABB change articles",
                   hill_metrics={"input change rows": counts["change rows"], "paired rows": counts["matched rows"]},
                   provenance={"path": target.relative_to(ROOT).as_posix(), "sha256": digest(target)}, device="cpu")


if __name__ == "__main__":
    main()
