"""Build deterministic grouped synthetic splits from reviewed catalog labels."""

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

TASK = Path(__file__).resolve().parents[1]
ROOT = TASK.parents[1]
BUNDLE = TASK / "deliverables/agenttrained"
sys.path[:0] = [str(ROOT), str(BUNDLE)]
from framework.datasets.registry import manifest, read_jsonl, validate_split_groups
from framework.methodology.state import write_json
from runtime.catalog import Catalog, terms

SPLITS = {
    "train": TASK / "datasets/syntheticdata/v1.jsonl",
    "development": TASK / "datasets/checkdata/goldensynthetic/v1.jsonl",
}
SEEDS = TASK / "data/synthetic-seeds.tsv"


def records(catalog, seeds):
    indexed = {leaf.rsplit("/", 1)[1]: leaf for leaf in catalog.leaves}
    counts = Counter()
    with seeds.open(encoding="utf-8") as stream:
        for seed in csv.DictReader(stream, delimiter="\t"):
            split, label, language, text = seed.values()
            expected = indexed[label] if label.isdecimal() else None
            group = expected.rsplit("/", 1)[0] if expected else label
            variants = (text, text.upper().replace(",", " /"), text.replace(", ", " • ")) if split == "train" else (text,)
            for variant, description in enumerate(variants):
                counts[split] += 1
                product_id = f"SYN-{split.upper()}-{counts[split]:04}"
                if variant == 1:
                    product = {"payload": {"motor": description}, "Artikelnummer": product_id}
                elif variant == 2:
                    product = {"sku": product_id, "SupplierId": "SYN-SUPPLIER",
                               "details": [{"value": description}], "Classificatie": "unverified"}
                else:
                    product = {"ProductId": product_id, "description": description}
                yield split, {
                    "id": product_id, "group": group, "source": "teacher-authored synthetic",
                    "label_status": "synthetic", "expected": expected, "language": language,
                    "completeness": "descriptive" if expected else "underspecified_or_ambiguous",
                    "input": product, "evidence_key": " ".join(terms(text)),
                }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirmation", action="store_true")
    args = parser.parse_args()
    catalog = Catalog(next((BUNDLE / "resources").glob("ezbase-*.json.gz")))
    seeds = TASK / "data/confirmation-seeds.tsv" if args.confirmation else SEEDS
    targets = {"confirmation": SPLITS["development"].with_name("confirmation-v1.jsonl")} if args.confirmation else SPLITS
    splits = {split: [] for split in targets}
    for split, record in records(catalog, seeds):
        splits[split].append(record)
    comparison = {split: read_jsonl(path) for split, path in SPLITS.items()} if args.confirmation else {}
    protected = TASK / "datasets/checkdata/golden/verified.jsonl"
    if protected.exists():
        comparison["protected"] = read_jsonl(protected)
    validate_split_groups({**comparison, **splits}, lambda record: (record["group"], record["evidence_key"]))
    for split, path in targets.items():
        rows = splits[split]
        payload = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode()
        if path.exists():
            if path.read_bytes() != payload:
                raise ValueError(f"Published dataset differs: {path}. Create a new dataset version.")
            if path.with_suffix(".manifest.json").exists():
                continue
        path.write_bytes(payload)
        data = manifest(
            path, version="confirmation-1.0.0" if args.confirmation else "1.0.0",
            split="development" if args.confirmation else split, origin="Teacher-authored from EZ-base class definitions",
            license_name="Repository-authored examples using public taxonomy identifiers",
            retrieval=path.relative_to(ROOT).as_posix(), created_at=datetime.now(timezone.utc).isoformat(),
        )
        write_json(path.with_suffix(".manifest.json"), {
            **data, "catalog": catalog.version, "records": len(rows),
            "seed_sha256": hashlib.sha256(seeds.read_bytes()).hexdigest(), "protected_records_used": 0,
        })


if __name__ == "__main__":
    main()
