"""Join frozen score slices and verify their official structured outputs."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from types import SimpleNamespace
import sys
from time import monotonic

from baseline import summarize
from breadth_retrieval import normalized_rows
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_evaluate import paired_measures
from hill_final_catalog_audit import validate_outputs
from hill_model import assert_inputs
from hill_rank_margin import choose, load_arm
from teacher import CATALOG, FOLDER, RELEASE, update_current


def outcome_metrics(rows):
    metrics = summarize(rows)
    eligible = metrics["eligible"]
    answered = metrics["correct"] + metrics["wrong"]
    return {**metrics, "eligible_issued": answered, "eligible_abstained": eligible - answered,
            "eligible_coverage": answered / eligible if eligible else None,
            "exact_rate_among_eligible_issued": metrics["correct"] / answered if answered else None,
            "eligible_overall_exact": metrics["correct"] / eligible if eligible else None}


def panel_results(descriptor, margins):
    rows = {row["id"]: row for row in normalized_rows(descriptor["panel"])}
    recorded = [row for data in descriptor["traces"] for row in load_arm(data)]
    measured = {row["id"] for row in recorded}
    wanted = set(rows)
    if len(recorded) != len(measured) or not measured <= wanted:
        raise ValueError("Repeated or unexpected classification identity")
    if descriptor.get("require_complete", True) and measured != wanted:
        raise ValueError(f"{len(wanted) - len(measured)} frozen identities are missing")
    if len({row["group"] for row in recorded}) != len(recorded):
        raise ValueError("A joined scoring panel repeats related articles")
    groups = defaultdict(list)
    for selected in recorded:
        row = rows[selected["id"]]
        if (selected["group"], selected["expected"], selected["language"]) != (
            row["group"], row["expected"], row["language"]
        ):
            raise ValueError("The result does not identify the source article")
        if choose(selected, margins)["prediction"] != selected["prediction"]:
            raise ValueError("The reference margin does not reproduce the saved model decision")
        pair = (choose(selected, {"first": 1.0, "later": 1.0}), selected)
        groups["all"].append(pair)
        for field in ("reference_grade", "scope_evidence", "source", "fixture_language", "format"):
            if field in row:
                groups[f"{field}::{row[field]}"].append(pair)
    metrics = {}
    for group, pairs in groups.items():
        metrics[group] = {"uniform": outcome_metrics([pair[0] for pair in pairs]),
                          "ranked": outcome_metrics([pair[1] for pair in pairs]),
                          "paired": paired_measures(pairs)}
    return rows, recorded, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    started = monotonic()
    sys.path.insert(0, str(RELEASE))
    from jsonschema import Draft202012Validator
    from runtime.catalog import Catalog
    from runtime.classifier import Classifier
    from runtime.ingest import Product

    catalog = Catalog(CATALOG)
    leaves = set(catalog.leaves)
    schema = read_json(RELEASE / "schemas/product-result.schema.json")
    Draft202012Validator.check_schema(schema)
    serializer = SimpleNamespace(manifest={"release_id": config["id"]}, catalog=catalog,
                                 reference={"id": config["model_identifier"]}, method="semantic-fusion",
                                 validator=Draft202012Validator(schema))
    results = {}
    output = FOLDER / f"{config['id']}-validated-results.jsonl"
    with output.open("x", encoding="utf-8") as stream:
        for label, descriptor in config["panels"].items():
            serializer.reference = {"id": descriptor.get("model_identifier", config["model_identifier"])}
            rows, scored, strata = panel_results(descriptor, config["rank_margin_policy"])
            payloads = validate_outputs(scored, catalog, leaves)
            statuses = Counter()
            for prediction in scored:
                row = rows[prediction["id"]]
                article = Product(row["source"], str(row.get("source_location") or row["id"]),
                                  row["id"], None, row["evidence"], row["language"])
                leaf = prediction["prediction"]
                status = "classified" if leaf else "needs_review"
                result = Classifier.finish(serializer, article, status,
                                           reason=None if leaf else "ambiguous_product",
                                           detail=catalog.result(leaf, "nl-NL") if leaf else None)
                statuses[status] += 1
                stream.write(json.dumps({"panel": label, "result": result}, ensure_ascii=False) + "\n")
            if payloads != statuses["classified"]:
                raise ValueError("The validated classified count differs from the selected model output")
            results[label] = {"frozen_records": len(rows), "scored_records": len(scored), "verified_payloads": payloads,
                              "schema_validated": len(scored), "statuses": statuses, "strata": strata}
    report = {"panels": results, "catalog": catalog.version, "invalid_catalog_paths": 0,
              "validated_structured_results": sum(result["schema_validated"] for result in results.values()),
              "output": {"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)},
              "seconds": monotonic() - started}
    receipt = FOLDER / f"{config['id']}.json"
    write_json(receipt, report)
    scores = {label: {name: stats["strata"]["all"][name] for name in ("uniform", "ranked")}
              for label, stats in results.items()}
    update_current(phase="Verified joined measurements and official result payloads",
                   scores=scores, hill_metrics={"schema-validated records": report["validated_structured_results"],
                                                "invalid catalog paths": report["invalid_catalog_paths"]},
                   provenance={"path": receipt.relative_to(ROOT).as_posix(), "sha256": digest(receipt)}, device="cpu")


if __name__ == "__main__":
    main()
