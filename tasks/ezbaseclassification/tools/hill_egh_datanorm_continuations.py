"""Corroborate clipped DATANORM text across the fixed-width word boundary."""

import argparse
from collections import Counter
from pathlib import Path
from time import monotonic

from breadth_retrieval import normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_compare_supplier_downloads import captions
from hill_egh_datanorm_titles import compare, short_fields, transliterated
from hill_model import assert_inputs
from teacher import FOLDER, update_current


def continuation(record):
    names = captions(record["source_evidence"])
    suffixes = short_fields(record["source_evidence"])
    targets = captions(record["reference_evidence"])
    if len(names) != 1 or len(suffixes) != 1 or len(targets) != 1:
        return None, None, None
    title, = names
    suffix, = suffixes
    expected = transliterated(targets[0])
    for joiner in (" ", ""):
        if not joiner and len(title) != 40:
            continue
        merged = title + joiner + suffix
        observed = transliterated(merged)
        if observed == expected:
            return "verified exact fixed-width join", targets[0], ""
        if len(expected) >= 15 and observed.startswith(expected):
            remainder = observed[len(expected):]
            if remainder.startswith((" ", ",", ";", "(", "/")):
                return "verified title prefix before extra detail", targets[0], remainder.strip()
    return None, None, None


def candidates(config, counts):
    seen = set()
    for row in normalized_rows(config["matched_records"]):
        if row["source"] != config["edition"]:
            continue
        identity = row["product_id"]
        if identity in seen:
            raise ValueError("Repeated primary article in the selected DATANORM export")
        seen.add(identity)
        counts["matched exact article IDs"] += 1
        current, _ = compare(row)
        if current == "unresolved text field shape":
            counts[current] += 1
            continue
        if current != "unresolved text difference":
            counts["previously resolved titles"] += 1
            continue
        status, title, evidence_suffix = continuation(row)
        if not status:
            counts["still unresolved title"] += 1
            continue
        counts[status] += 1
        yield {**row, "continuation_status": status, "corroborated_title": title,
               "remaining_normalized_evidence": evidence_suffix}
    if len(seen) != config["expected_articles"]:
        raise ValueError("The reassembled text does not cover the registered source ledger")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    counts = Counter()
    rows = persist(FOLDER / f"{config['id']}.jsonl.gz", candidates(config, counts))
    report = FOLDER / f"{config['id']}.json"
    write_json(report, {"counts": counts, "additional_article_descriptions": rows, "training_eligible": False,
                        "seconds": monotonic() - started})
    update_current(phase=f"Corroborated {rows['records']:,} additional DATANORM title boundaries",
                   hill_metrics=dict(counts), provenance={"path": report.relative_to(ROOT).as_posix(),
                                                        "sha256": digest(report)}, device="cpu")


if __name__ == "__main__":
    main()
