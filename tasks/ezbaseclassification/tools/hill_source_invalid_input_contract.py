"""Verify native missing-identifier and identifier-only outcomes in the official classifier contract."""

import argparse
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import sys
from time import monotonic

from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_model import assert_inputs
from teacher import FOLDER, RELEASE, update_current


def collect(sources, reader):
    selected = []
    measured = {}
    for scope, specification in sources.items():
        input_path = ROOT / specification["path"]
        counts = Counter()
        selected_count = 0
        for record in reader(input_path, {}):
            counts["records decoded"] += 1
            if record.reason:
                counts[record.reason] += 1
            if scope == "missing product IDs" and record.reason == "missing_product_id":
                selected.append((scope, record, "invalid_input", "missing_product_id"))
            if scope == "identifier-only stress fixtures" and record.product_id and not record.reason:
                counts["identified source records"] += 1
                if selected_count < specification["example_limit"]:
                    selected.append((scope, replace(record, evidence=""), "needs_review", "insufficient_information"))
                    selected_count += 1
        if counts["records decoded"] != specification["expected_records"]:
            raise ValueError("A verified source record count changed before the native contract check")
        for reason, expected in specification.get("expected_counts", {}).items():
            if counts[reason] != expected:
                raise ValueError(f"The verified native source reason count changed: {reason}")
        measured[scope] = counts
    return selected, measured


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog
    from runtime.classifier import Classifier
    from tasks.ezbaseclassification.deliverables.agenttrained.runtime.downloaded_supplier import records_for

    classifier = Classifier(RELEASE, method="semantic-hybrid")
    classifier.catalog = Catalog(ROOT / config["current_catalog"])
    decisions, measurements = collect(config["sources"], records_for)
    if not decisions:
        raise ValueError("No invalid or insufficient native article was available for validation")
    classifications = Counter()
    output = FOLDER / f"{config['id']}-invalid-and-insufficient-results.jsonl"
    with output.open("x", encoding="utf-8") as stream:
        for scope, product, status, reason in decisions:
            for locale in config["request_locales"]:
                result, diagnostics = classifier.classify(product, requested=locale)
                classification, = result["Classification"]
                if (result["ProductId"] != product.product_id or result["Source"]["Locator"] != product.location or
                        result["Source"]["File"] != product.source or classification["Status"] != status or
                        classification["Reason"] != {"Code": reason} or classification["EzBaseClassification"] is not None or
                        diagnostics["candidates"] or diagnostics["model_seconds"] is not None):
                    raise ValueError("The official output altered the source identity or attempted a semantic guess")
                classifications[status] += 1
                stream.write(json.dumps({"scope": scope, "result": result}, ensure_ascii=False, allow_nan=False) + "\n")
    report = FOLDER / f"{config['id']}.json"
    write_json(report, {"sources": measurements, "valid_json_statuses": classifications,
                        "checked_articles": len(decisions), "new_model_forwards": 0,
                        "expected_locales": config["request_locales"], "seconds": monotonic() - started,
                        "results": {"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}})
    update_current(phase="Validated official invalid or incomplete source outcomes and original locations",
                   hill_metrics=dict(classifications), device="cpu",
                   provenance={"path": report.relative_to(ROOT).as_posix(), "sha256": digest(report)})


if __name__ == "__main__":
    main()
