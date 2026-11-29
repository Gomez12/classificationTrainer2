"""Find original supplier inputs that meet the qualified-title experiment boundary."""

import argparse
from collections import Counter
from pathlib import Path
import re
from time import monotonic

from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_confidence_diverse_supplier_captions import source_rows
from hill_confidence_title_variant_trial import supported_variant
from hill_model import assert_inputs, bounded_stop
from tasks.ezbaseclassification.deliverables.Cliscript.classify import load_reference, terms
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.catalog_evidence import literal
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.confidence_context import ConfidenceContext, canonical_fields
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.confidence_pasted_supplier import confidence_evidence
from teacher import FOLDER, PROGRESS, update_current

from runtime.product_names import DESCRIPTION_FIELDS, TITLE_FIELDS


def scan(config, progress, catalog, stop):
    context = ConfidenceContext(catalog, terms, TITLE_FIELDS, DESCRIPTION_FIELDS)
    assortment = re.compile(r"(?:assortiment|sortiment|assortment)\s*:", re.I)
    order = re.compile(r"(?:" + "|".join(map(re.escape, sorted(context.agreement.order_fields))) + r")\s*:", re.I)
    counts, formats, witnesses = Counter(), Counter(), {}
    began_update = monotonic()
    profile = read_json(ROOT / config["download_profile"])
    for row, _, format_name in source_rows(config, progress, profile):
        if monotonic() >= stop:
            raise TimeoutError("The complete review-source availability scan exceeded its bound")
        counts["source_rows"] += 1
        counts["full_download_rows"] += row.get("complete_download_scan", False)
        if monotonic() - began_update > 40:
            update_current(phase=f"Checked qualified-title field availability on {counts['source_rows']:,} original rows",
                           hill_metrics=dict(counts), device="cpu")
            began_update = monotonic()
        original = row["evidence"]
        if row["reason"] or not row["product_id"] or not assortment.search(original):
            continue
        counts["assortment_field_candidates"] += 1
        if not order.search(original):
            continue
        counts["assortment_and_supplied_field_candidates"] += 1
        evidence = canonical_fields(confidence_evidence(original, terms))
        items = {literal(value) for field in evidence.split(" | ")
                 for key, _, value in (field.partition(": "),) if key in context.agreement.order_fields and value}
        if len(items) != 1:
            continue
        leaves = context.agreement.items.get(next(iter(items)), ())
        matched = [leaf for leaf in leaves if supported_variant(evidence, context, leaf)]
        if len(matched) != 1:
            continue
        counts["confirmed_field_pattern"] += 1
        formats[format_name] += 1
        if len(witnesses) < 15:
            witnesses.setdefault((row["product_id"], matched[0]), {
                "product_id": row["product_id"], "source": row["file"], "format": format_name,
                "unreviewed_candidate": matched[0], "raw_evidence": original})
    return counts, formats, list(witnesses.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    began = monotonic()
    progress = read_json(PROGRESS)
    stop = bounded_stop(began, config, progress, reserve=27)
    catalog = load_reference("cpu")[2]
    counts, formats, witnesses = scan(config, progress, catalog, stop)
    path = FOLDER / f"{config['id']}.json"
    write_json(path, {"catalog": catalog.version, "counts": counts, "formats": formats,
                      "unreviewed_examples": witnesses, "new_model_forwards": 0, "seconds": monotonic() - began})
    update_current(phase="Verified original supplier field availability for the qualified title condition",
                   hill_metrics=dict(counts), device="cpu",
                   provenance={"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)})


if __name__ == "__main__":
    main()
