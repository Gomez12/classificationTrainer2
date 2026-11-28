"""Find original supplier examples to review after a scoped retrieval experiment."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from hashlib import sha256
import heapq
from pathlib import Path
import sys
from time import monotonic
from unicodedata import normalize

from breadth_retrieval import normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_corroborated_supplier_types import compile_rules, nominate, source_fields
from hill_model import assert_inputs, bounded_stop
from teacher import FOLDER, INPUT, PROGRESS, RELEASE, update_current
from training_evidence_identity import training_evidence_key


def identity(value):
    return normalize("NFC", value.strip()).casefold()


def sample(bucket, item, priority, limit):
    entry = (-int.from_bytes(priority, "big"), item["location"], item["product_id"], item)
    if len(bucket) < limit:
        heapq.heappush(bucket, entry)
    elif entry[0] > bucket[0][0]:
        heapq.heapreplace(bucket, entry)


def collect(config, rules, product_fields, records_for, stop):
    previously_reviewed = list(normalized_rows(config["previously_reviewed"]))
    earlier_ids = {identity(row["product_id"]) for row in previously_reviewed}
    earlier_evidence = {training_evidence_key(row) for row in previously_reviewed}
    collected = defaultdict(list)
    totals = defaultdict(Counter)
    seen_ids = set()
    path_count = 0
    for source, details in config["sources"].items():
        source_totals = totals[source]
        for product in records_for(INPUT / source, {}):
            if monotonic() >= stop:
                raise TimeoutError("The full native transfer source scan exceeded its experiment interval")
            source_totals["read"] += 1
            if product.reason or not product.product_id or not product.evidence:
                source_totals["excluded incomplete"] += 1
                continue
            identifier = identity(product.product_id)
            if identifier in earlier_ids or (details["supplier_group"], identifier) in seen_ids:
                source_totals["excluded repeated identity"] += 1
                continue
            seen_ids.add((details["supplier_group"], identifier))
            item = {**asdict(product), "file": source, "supplier_group": details["supplier_group"],
                    "format": details["format"]}
            if training_evidence_key(item) in earlier_evidence:
                source_totals["excluded repeated evidence"] += 1
                continue
            rule, path, _ = nominate(product.evidence, rules, product_fields)
            title, description, _ = source_fields(product.evidence, product_fields)
            if rule:
                choice = rule
                source_totals[f"rule screening match: {rule}"] += 1
            elif any(patterns["title"] and all(pattern.search(title) for pattern in patterns["title"])
                     for _, patterns in rules.values()):
                choice = "related evidence"
                source_totals["related text"] += 1
            elif title and len(description) > 35:
                choice = "general family sample"
            else:
                continue
            key = source, choice
            priority = sha256(f"{config['seed']}|{source}|{identifier}".encode()).digest()
            sample(collected[key], {**item, "screening_group": choice, "screening_path": path},
                   priority, config["maximum_per_source_and_screen"])
        if source_totals["read"] != details["articles"]:
            raise ValueError(f"Reviewed input inventory changed in {source}")
        path_count += 1
        update_current(phase=f"Screened original product facts in {path_count} supplier export files",
                       hill_metrics={"files screened": path_count,
                                     "article rows read": sum(value["read"] for value in totals.values())}, device="cpu")
    return (item for key in sorted(collected) for _, _, _, item in sorted(collected[key], reverse=True)), totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    progress = read_json(PROGRESS)
    for name, metadata in config["sources"].items():
        if progress["input_fingerprints"][f"DirtyInputData/{name}"] != metadata["sha256"]:
            raise ValueError(f"Input differs from the registered profile: {name}")
    stop = bounded_stop(started, config, progress, reserve=35)
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog
    from runtime.role_retrieval import product_fields
    from tasks.ezbaseclassification.deliverables.agenttrained.runtime.downloaded_supplier import records_for

    rules = compile_rules(Catalog(ROOT / config["current_catalog"]), config["rules"])
    examples, totals = collect(config, rules, product_fields, records_for, stop)
    path = FOLDER / f"{config['id']}.json"
    sample_panel = persist(path.with_suffix(".jsonl.gz"), examples)
    write_json(path, {"sample": sample_panel, "screening": totals, "files": config["sources"],
                      "total_read": sum(row["read"] for row in totals.values()), "training_eligible": False,
                      "seconds": monotonic() - started})
    update_current(phase=f"Froze {sample_panel['records']} original supplier examples for independent review",
                   hill_metrics={"unlabeled original views": sample_panel["records"]},
                   provenance={"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)}, device="cpu")


if __name__ == "__main__":
    main()
