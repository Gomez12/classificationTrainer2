"""Measure German catalogue search terms derived from literal KAISER product evidence."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import re
import sys
from time import monotonic
from unittest.mock import patch

from breadth_retrieval import normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_compare_supplier_downloads import captions
from hill_model import assert_inputs
from hill_multiview_menus import record_measure
from teacher import FOLDER, RELEASE, update_current


TYPE_TERMS = (
    (re.compile(r"^(unterputz|hohlwand) (gerätedose|geräte-verbindungsdose)\b", re.IGNORECASE),
     "Einbaudose", "Kunststoff"),
    (re.compile(r"^betonbau(?: b[12])? decken-verbindungsdose\b", re.IGNORECASE),
     "Zentralverteildose", "Kunststoff"),
    (re.compile(r"^verschluss(schraube|stopfen) (?:kst\.|kunststoff) (?:pg|m)\s*\d", re.IGNORECASE),
     "Blindstopfen", "Kunststoff"),
    (re.compile(r"^(glasfaser|lwl) patchkabel\b", re.IGNORECASE), "Glasfaserkabel", None),
)


def plastic_products(path, selected, reader):
    original = reader.bmecat_record
    verified = set()

    def inspect(element, origin, ordinal, metadata):
        row = original(element, origin, ordinal, metadata)
        if row.product_id in selected:
            materials = set()
            for feature in (node for node in element.iter() if reader.name(node) == "FEATURE"):
                fields = {reader.name(field): reader.text(field) for field in feature}
                if fields.get("FNAME") == "EF002169":
                    materials.add(fields.get("FVALUE"))
            if materials == {"EV000139"}:
                verified.add(row.product_id)
        return row

    source = {}
    with patch.object(reader, "bmecat_record", inspect):
        for _ in reader.bmecat_records(path, source):
            pass
    if not source.get("supplier", "").casefold().startswith("kaiser "):
        raise ValueError("The configured source is not the verified KAISER export")
    return verified


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog
    from tasks.ezbaseclassification.deliverables.agenttrained.runtime import downloaded_supplier

    catalog = Catalog(ROOT / config["current_catalog"])
    domain = defaultdict(list)
    for leaf in catalog.leaves:
        if leaf.startswith("20323/"):
            domain[catalog.labels(leaf, "de")[-1]].append(leaf)
    source = list(normalized_rows(config["ungraded"]))
    reviewed = {row["id"]: row for row in normalized_rows(config["reviewed"])}
    physical = plastic_products(ROOT / config["bmecat"], {row["product_id"] for row in source}, downloaded_supplier)
    counts, before_metrics, after_metrics = Counter(), Counter(), Counter()

    def variants():
        for row in source:
            names = captions(row["workbook_evidence"])
            source_id = row["product_id"]
            matched = next(((term, qualifier) for pattern, term, qualifier in TYPE_TERMS
                            if len(names) == 1 and pattern.search(names[0])), None)
            base = row["menus"]["catalog_evidence"]
            type_options, term = [], None
            if matched:
                term, qualifier = matched
                if qualifier is None or source_id in physical:
                    label = f"{term}, {qualifier}" if qualifier else term
                    type_options = domain[label]
                counts[f"literal type evidence for {term}"] += 1
                counts[f"confirmed type options for {term}"] += bool(type_options)
            updated = list(dict.fromkeys(type_options + base))[:8]
            counts["products"] += 1
            counts["changed options or order"] += updated != base
            if row["id"] in reviewed:
                expected = reviewed[row["id"]]["expected"]
                record_measure(before_metrics, base, base, expected)
                record_measure(after_metrics, updated, base, expected)
                counts["changed manually reviewed controls"] += not expected and updated != base
            yield {**row, "catalog_terms": term, "verified_plastic": source_id in physical,
                   "type_options": type_options, "type_candidate_menu": updated}

    trace = persist(FOLDER / f"{config['id']}-localized-type-menus.jsonl.gz", variants())
    path = FOLDER / f"{config['id']}.json"
    write_json(path, {"catalog": catalog.version, "counts": counts, "baseline": before_metrics,
                      "challenger": after_metrics, "trace": trace, "seconds": monotonic() - started,
                      "scope": "Exploratory shortlist additions for literal supplier types and verified material."})
    update_current(phase=f"Measured localized candidate terms on {trace['records']} frozen products",
                   hill_metrics=dict(counts), provenance={"path": path.relative_to(ROOT).as_posix(),
                                                          "sha256": digest(path)}, device="cpu")


if __name__ == "__main__":
    main()
