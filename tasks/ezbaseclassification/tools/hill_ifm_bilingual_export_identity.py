"""Audit exact article identities across both supplier languages and four export layouts."""

import argparse
from collections import Counter
from pathlib import Path
import sys
from time import monotonic

from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_compare_supplier_downloads import captions, workbook_groups
from hill_model import assert_inputs, bounded_stop
from hill_reviewed_pdf_products import fold
from teacher import FOLDER, PROGRESS, RELEASE, update_current


def edition_coverage(entries, observed):
    coverage = {}
    for edition in sorted({item["edition"] for item in entries.values()}):
        files = [key for key, item in entries.items() if item["edition"] == edition]
        identities = [set(observed[key]) for key in files]
        shared, union = set.intersection(*identities), set.union(*identities)
        coverage[edition] = {"files": len(files), "matching_all_layouts_languages": len(shared),
                             "distinct_in_edition": len(union), "partial_export_ids": sorted(union - shared)}
    return coverage


def compare(entries, observed, anchors):
    changes, comparisons = [], {}
    for key, item in entries.items():
        reference = anchors[item["language"]]
        if key == reference:
            continue
        here, there = observed[key], observed[reference]
        together = here.keys() & there.keys()
        counts = Counter()
        for ident in sorted(together):
            if len(here[ident]) != 1 or len(there[ident]) != 1:
                counts["nonunique exact ID"] += 1
                continue
            current, = here[ident]
            original, = there[ident]
            before = tuple(map(fold, captions(current.evidence)))
            after = tuple(map(fold, captions(original.evidence)))
            status = "missing title" if not before or not after else "same title" if before == after else "different title"
            counts[status] += 1
            if status != "same title":
                changes.append({"product_id": ident, "source": key, "reference": reference,
                                "source_title": captions(current.evidence), "reference_title": captions(original.evidence),
                                "source_location": current.location, "reference_location": original.location,
                                "status": status})
        comparisons[key] = {"reference": reference, "exact_ids_in_both": len(together),
                            "only_in_source": len(here.keys() - there.keys()), "only_in_reference": len(there.keys() - here.keys()),
                            "title_agreement": counts}
    return comparisons, changes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    stop = bounded_stop(started, config, read_json(PROGRESS), reserve=30)
    sys.path.insert(0, str(RELEASE))
    from tasks.ezbaseclassification.deliverables.agenttrained.runtime.downloaded_supplier import records_for

    entries = config["sources"]
    observed, footprints = {}, {}
    for key, item in entries.items():
        if monotonic() >= stop:
            raise TimeoutError("The complete bilingual inventory did not finish")
        path = item["path"]
        metadata = {}
        groups, counts = workbook_groups(ROOT / path, records_for, metadata)
        if item["layout"].startswith("BMEcat") and not fold(metadata.get("supplier", "")).startswith("ifm electronic"):
            raise ValueError(f"The manufacturer metadata does not match {key}")
        observed[key] = groups
        footprints[key] = {**item, "sha256": config["inputs"][path], "rows": counts,
                           "decoded_languages": Counter(product.language for values in groups.values() for product in values),
                           "read_version": metadata.get("version")}
    anchors = config["anchors"]
    comparisons, changes = compare(entries, observed, anchors)
    edition = edition_coverage(entries, observed)
    common = set.intersection(*(set(rows) for rows in observed.values()))
    all_ids = set.union(*(set(rows) for rows in observed.values()))
    variants = []
    for ident in sorted(all_ids - common):
        variants.append({"product_id": ident, "present": {key: [{"location": value.location, "title": captions(value.evidence)}
                                                                  for value in rows[ident]]
                                                           for key, rows in observed.items() if ident in rows}})
    product_ids = []
    for ident in sorted(all_ids):
        locales = {}
        for locale, key in anchors.items():
            values = observed[key].get(ident, ())
            if len(values) == 1:
                value, = values
                locales[locale] = {"source": key, "location": value.location, "evidence": value.evidence}
        product_ids.append({"product_id": ident, "matched_every_file": ident in common, "locales": locales})
    result = FOLDER / f"{config['id']}.json"
    products = persist(FOLDER / f"{config['id']}-exact-source-identities.jsonl.gz", product_ids)
    titles = persist(FOLDER / f"{config['id']}-title-variants.jsonl.gz", changes)
    write_json(result, {"files": len(entries), "source_inventory": footprints, "title_matches": comparisons,
                        "editions": edition, "unique_product_ids": len(all_ids), "ids_in_every_file": len(common),
                        "export_membership_variations": variants, "matched_identity_rows": products,
                        "title_variant_rows": titles, "training_eligible": False, "seconds": monotonic() - started})
    update_current(phase=f"Verified bilingual export membership for {len(all_ids):,} supplier article IDs",
                   hill_metrics={"export files": len(entries), "IDs in every file": len(common), "title variants": len(changes)},
                   provenance={"path": result.relative_to(ROOT).as_posix(), "sha256": digest(result)}, device="cpu")


if __name__ == "__main__":
    main()
