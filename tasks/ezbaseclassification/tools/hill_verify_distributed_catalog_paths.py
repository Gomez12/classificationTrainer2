"""Test complete catalog path resolution from separately named product fields."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys
from time import monotonic

from breadth_retrieval import normalized_rows
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_model import assert_inputs, bounded_stop
from teacher import FOLDER, PROGRESS, RELEASE, TASK, update_current


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    stop = bounded_stop(started, config, read_json(PROGRESS), reserve=30)
    sys.path[:0] = [str(TASK / "deliverables"), str(RELEASE)]
    from agenttrained.runtime.assortment_fields import AssortmentFields
    from runtime.catalog import Catalog
    from runtime.classifier import Classifier
    from runtime.ingest import Product
    from runtime.product_names import DESCRIPTION_FIELDS, TITLE_FIELDS

    catalog = Catalog(ROOT / config["current_catalog"])
    matcher = AssortmentFields(catalog, TITLE_FIELDS, DESCRIPTION_FIELDS)
    serializer = Classifier(RELEASE, method="lexical")
    serializer.catalog = catalog
    serializer.manifest = {**serializer.manifest, "release_id": config["id"]}
    totals = defaultdict(Counter)
    reached = set()
    checks = defaultdict(list)
    fixtures = {}
    verified = 0
    last = started
    old = set()
    for row in normalized_rows(config["previous_menus"]):
        if row["expected"] and row["expected"] in row["menus"]["sold_projection"]:
            old.add(row["expected"])
    previously_missing = set(catalog.leaves) - old
    for row in normalized_rows(config["panel"]):
        if monotonic() >= stop:
            raise TimeoutError("Distributed path verification exceeded its bounded interval")
        expected = row["expected"]
        evidence = row["evidence"]
        proposed = matcher.match(evidence)
        if proposed and proposed != expected:
            raise ValueError(f"Distributed independent fields issued a wrong exact path in {row['id']}")
        for key in ("all", f"locale::{row['fixture_language']}", f"format::{row['format']}", f"layout::{row['layout']}"):
            counts = totals[key]
            counts["records"] += 1
            counts["eligible"] += bool(expected)
            counts["resolved"] += bool(proposed)
            counts["review"] += not proposed
        if not proposed:
            bucket = "positive reviewed" if expected else "review"
            if len(checks[bucket]) < 22:
                checks[bucket].append({"id": row["id"], "expected": expected, "evidence": evidence})
            continue
        reached.add(proposed)
        product = Product("synthetic-distributed-catalog", row["id"], row["id"], None, evidence, row["language"])
        output = serializer.finish(product, "classified", detail=catalog.result(proposed, "nl-NL"))
        payload = output["Classification"][0]["EzBaseClassification"]
        if "/".join(payload[f"Classification{depth}Id"] for depth in range(1, 5)) != proposed:
            raise ValueError("The published payload lost a hierarchy component")
        if proposed not in fixtures:
            fixtures[proposed] = evidence
            conflict = f"{evidence} | Department: Conflicting fixture department"
            if matcher.match(conflict):
                raise ValueError("An exact classifier accepted contradictory hierarchy fields")
            verified += 1
        if expected in previously_missing and len(checks["rescued leaves"]) < 30:
            checks["rescued leaves"].append({"id": row["id"], "expected": expected, "evidence": evidence})
        if monotonic() - last >= 30:
            last = monotonic()
            update_current(phase=f"Validated distributed exact paths across {len(reached):,} current leaves",
                           hill_metrics={"current classes": len(reached), "conflict checks": verified}, device="cpu")
    native = {}
    for name, descriptor in config["native"].items():
        counts = Counter()
        for row in normalized_rows(descriptor):
            path = matcher.match(row["evidence"])
            counts.update({"records": 1, "activation": bool(path), "matches_reference": path == row["expected"] if path else False,
                           "conflicts_reference": path != row["expected"] if path else False})
        native[name] = counts
    receipt = FOLDER / f"{config['id']}.json"
    report = {"catalog": catalog.version, "catalog_classes": len(catalog.leaves), "resolved_leaves": len(reached),
              "unresolved_leaves": sorted(set(catalog.leaves) - reached), "validated_conflict_controls": verified,
              "all_fields": totals, "still_missing_after_both_paths": sorted(previously_missing - reached),
              "recovered_previously_missing": sorted(previously_missing & reached), "native_applicability": native,
              "examples": checks, "scope": "Explicit hierarchy and supplied item fixtures. No free-text automation claim.",
              "seconds": monotonic() - started}
    write_json(receipt, report)
    update_current(phase=f"Validated output for {len(reached):,} exact classes with separate hierarchy fields",
                   hill_metrics={"verified current classes": len(reached), "valid document outputs": totals["all"]["resolved"],
                                 "rejected conflict controls": verified},
                   provenance={"path": receipt.relative_to(ROOT).as_posix(), "sha256": digest(receipt)}, device="cpu")


if __name__ == "__main__":
    main()
