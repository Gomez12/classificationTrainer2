"""Check agreement between short and complete hierarchy views on matched supplier decisions."""

import argparse
from pathlib import Path
from time import monotonic

from baseline import summarize
from breadth_retrieval import normalized_rows
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_catalog_coverage_inventory import source_rows
from hill_evaluate import paired_measures
from hill_model import assert_inputs
from teacher import FOLDER, update_current


def compare(cohort):
    cases = {row["id"]: row for row in normalized_rows(cohort["panel"])}
    seen, pairs, changes = set(), [], []
    for item in source_rows(cohort["trace"]):
        before, after = item["reference"], item["candidate"]
        identity = before["id"]
        fixture = cases[identity]
        if (identity in seen or item["evidence"] != fixture["evidence"] or "challenger_evidence" in item or
                any(before[field] != fixture[field] or after[field] != fixture[field]
                    for field in ("id", "group", "expected", "menu", "language", "format"))):
            raise ValueError("Both hierarchy choices must describe the same article and catalog options")
        seen.add(identity)
        agreed = before["prediction"] if before["prediction"] == after["prediction"] else None
        if before["prediction"] != agreed:
            changes.append({"id": identity, "group": fixture["group"], "before": before["prediction"],
                            "full": after["prediction"], "expected": fixture["expected"],
                            "evidence": fixture["evidence"]})
        pairs.append((before, {**before, "prediction": agreed}))
    if seen != cases.keys():
        raise ValueError("Frozen hierarchy comparison is incomplete")
    return {"baseline": summarize(a for a, _ in pairs), "challenger": summarize(b for _, b in pairs),
            "paired": paired_measures(pairs), "changed_to_review": changes,
            "groups": len({row["group"] for row in cases.values()})}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    results = {name: compare(cohort) for name, cohort in config["cohorts"].items()}
    output = FOLDER / f"{config['id']}.json"
    write_json(output, {"cohorts": results, "new_model_forwards": 0, "seconds": monotonic() - started})
    update_current(phase="Replayed agreement on both independent supplier experiment panels",
                   hill_metrics={name: len(result["changed_to_review"]) for name, result in results.items()},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
