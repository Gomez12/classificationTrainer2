"""Separate kit quantity variation from conflicting article details."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from time import monotonic

from breadth_retrieval import normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_model import assert_inputs
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.catalog_evidence import literal
from teacher import FOLDER, update_current


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    rows, partners = defaultdict(list), defaultdict(set)
    for row in normalized_rows(config["rows"]):
        rows[row["product_id"]].append(row)
        partners[row["partner_part"]].add(row["product_id"])
    counts, trusted, issues = Counter(), [], []
    for identity, records in rows.items():
        partner_ids = {row["partner_part"] for row in records}
        descriptions = {literal(row["description"]) for row in records}
        quantities = {row["kit_quantity"] for row in records}
        flags = []
        if len(partner_ids) != 1:
            flags.append("printed partner number varies")
        if any(len(partners[part]) != 1 for part in partner_ids):
            flags.append("partner number also printed with another article")
        if len(descriptions) != 1:
            flags.append("printed description varies")
        counts.update(flags)
        counts["kit quantity varies"] += len(quantities) > 1
        if flags:
            issues.append({"product_id": identity, "flags": flags, "examples": [
                {"description": description, "locations": [
                    {"page": row["page"], "line": row["line"], "partner_part": row["partner_part"]}
                    for row in records if literal(row["description"]) == description]}
                for description in sorted(descriptions)]})
        else:
            trusted.append({**records[0], "all_occurrences": len(records), "kit_quantities_seen": sorted(quantities),
                            "label_status": "awaiting independent review"})
    output = FOLDER / f"{config['id']}.json"
    panel = persist(FOLDER / f"{config['id']}-consistent-article-candidates.jsonl.gz", trusted)
    report = {"distinct_printed_articles": len(rows), "consistent_article_candidates": panel,
              "ambiguous_article_count": len(issues), "flags": counts, "issues": issues,
              "training_eligible": False, "seconds": monotonic() - started}
    write_json(output, report)
    update_current(phase=f"Compared identity and description agreement for {len(rows)} first-aid component numbers",
                   hill_metrics={"consistent groups": len(trusted), "conflicting groups": len(issues)},
                   provenance={"path": output.relative_to(ROOT).as_posix(),"sha256":digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
