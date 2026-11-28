"""Replay source-confirmed physical contradictions on frozen native decisions."""

import argparse
from collections import Counter
from pathlib import Path
from time import monotonic

from baseline import summarize
from breadth_retrieval import normalized_rows
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_catalog_coverage_inventory import source_rows
from hill_evaluate import paired_measures
from hill_model import assert_inputs
from teacher import FOLDER, update_current


def locators(rows):
    return {(row["page"], row["line"], row["description"], row["product_id"]) for row in rows}


def compare(panel, trace, verified):
    by_id = {row["id"]: row for row in normalized_rows(panel)}
    seen, changes, pairs = set(), [], []
    counts = Counter()
    for row in source_rows(trace):
        current = row["candidate"]
        key = current["id"]
        case = by_id[key]
        if (key in seen or row["evidence"] != case["evidence"] or
                row.get("challenger_evidence", row["evidence"]) != case["challenger_evidence"] or
                current["menu"] != case["candidate_menu"] or
                any(current[field] != case[field] for field in ("group", "expected", "language", "format"))):
            raise ValueError("The recorded decision does not match the frozen evidence")
        seen.add(key)
        outcome = current
        if evidence := verified.get(case["product_id"]):
            locations = locators(case["locations"])
            if (len(locations) >= 2 and locators(evidence["rows"]) >= locations and
                    len({location[2] for location in locations}) >= 2 and
                    all(location[2] in case["challenger_evidence"] for location in locations)):
                counts["matched conflicts in the verified source scope"] += 1
                outcome = {**current, "prediction": None}
                if current["prediction"]:
                    changes.append({"id": key, "product_id": case["product_id"],
                                    "before": current["prediction"], "source_locations": case["locations"],
                                    "reason": evidence["reason"]})
        pairs.append((current, outcome))
    if seen != by_id.keys():
        raise ValueError("Missing scored decisions for the frozen source conflict panel")
    return {"baseline": summarize(a for a, _ in pairs), "challenger": summarize(b for _, b in pairs),
            "paired": paired_measures(pairs), "changes": changes, "counts": counts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    verified = {row["product_id"]: row for row in normalized_rows(config["verified"]) if
                row["disposition"] == "conflicting physical evidence"}
    comparison = compare(config["panel"], config["trace"], verified)
    report = FOLDER / f"{config['id']}.json"
    write_json(report, {**comparison, "scope": "manually verified printed source conflicts",
                        "new_model_forwards": 0, "seconds": monotonic() - started})
    update_current(phase="Replayed source-confirmed review decisions for printed identity conflicts",
                   hill_metrics=dict(comparison["counts"]), device="cpu",
                   provenance={"path": report.relative_to(ROOT).as_posix(), "sha256": digest(report)})


if __name__ == "__main__":
    main()
