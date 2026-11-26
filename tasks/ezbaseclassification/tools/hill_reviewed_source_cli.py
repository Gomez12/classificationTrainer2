"""Score a reviewed supplier export through the sealed CLI classification path."""

import argparse
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import sys
from time import monotonic

from baseline import summarize
from breadth_retrieval import normalized_rows
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_model import assert_inputs, bounded_stop
from teacher import FOLDER, PROGRESS, RELEASE, update_current


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    progress = read_json(PROGRESS)
    stop = bounded_stop(started, config, progress, reserve=35)
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog
    from runtime.classifier import Classifier
    from runtime.ingest import Product
    from runtime.supplier_input import iter_file_products

    cases = list(normalized_rows(config["panel"]))
    expected = {case["source_product_id"]: case for case in cases}
    if len(expected) != config["panel"]["records"]:
        raise ValueError("The reviewed panel contains repeated product identifiers")
    if "source_path" in config:
        source = ROOT / config["source_path"]
        products = iter_file_products(source, source.suffix.lower())
        input_scope = "supplier source file"
    else:
        products = (Product(case["source"], case["source_locator"], case["source_product_id"], None,
                            case["evidence"], case["language"]) for case in cases)
        input_scope = "fingerprinted supplier evidence after normalization"
    model = ROOT / progress["model"]["download_path"]
    baseline = Classifier(RELEASE, model, "cpu")
    reference = Catalog(ROOT / config["current_catalog"])
    for row in expected.values():
        path = row["expected"]
        if path not in baseline.catalog.leaves or any(
            baseline.catalog.labels(path, lang) != reference.labels(path, lang)
            for lang in reference.languages
        ):
            raise ValueError("The reviewed class changed between catalog revisions")
    rows = []
    trace = FOLDER / f"{config['id']}.jsonl"
    with closing(products) as stream, trace.open("x", encoding="utf-8") as out:
        for product in stream:
            if monotonic() >= stop:
                break
            row = expected.pop(product.product_id)
            if (row["evidence"], row["language"], row["source_locator"]) != (
                product.evidence, product.language, product.location
            ):
                raise ValueError("Input reader and reviewed article differ")
            output, details = baseline.classify(product, "nl-NL")
            classification = output["Classification"][0]
            data = classification["EzBaseClassification"]
            prediction = "/".join(data[f"Classification{level}Id"] for level in range(1, 5)) if data else None
            fields = ("id", "group", "source", "expected", "format", "language", "fixture_language", "kind")
            measurement = {
                **{key: row[key] for key in fields},
                "prediction": prediction, "answer": details.get("model_choice") or "X",
                "menu": details.get("candidates", []), "status": classification["Status"],
                "group_hash": row["source_group_sha256"], "seconds": details["seconds"], "raw": output,
            }
            rows.append(measurement)
            out.write(json.dumps(measurement, ensure_ascii=False) + "\n")
            out.flush()
    if not rows:
        raise RuntimeError("No supplier outcome was recorded")
    counts = summarize(rows)
    path = FOLDER / f"{config['id']}.json"
    report = {
        "baseline": counts, "statuses": Counter(row["status"] for row in rows), "input_scope": input_scope,
        "distinct_supplier_groups": len({row["group_hash"] for row in rows}),
        "distinct_catalog_families": len({row["group"] for row in rows}),
        "trace": {"path": trace.relative_to(ROOT).as_posix(), "sha256": digest(trace)},
        "seconds": monotonic() - started,
    }
    write_json(path, report)
    update_current(phase=f"Scored {len(rows)} reviewed supplier products through the sealed CLI path",
                   hill_metrics=counts, device="cpu")


if __name__ == "__main__":
    main()
