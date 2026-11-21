"""Publish independent, authored product evidence in supplier-style formats."""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path

from catalog_article_role_data import excluded_families
from catalog_breadth_data import Catalog, COPY, LANGUAGES, ROOT, TASK
from framework.datasets.registry import validate_split_groups
from framework.methodology.state import digest, identifier, read_json, write_json


STEM = "natural-product-evidence-v1"
SOURCE = TASK / "experiments/candidates/label-coverage/natural-product-evidence-v1.tsv"
SPLITS = ("development", "confirmation")
FORMATS = {"json", "xml", "xlsx", "zip"}


def records(catalog, authored, exclusions, case_prefix="SYN-NATURAL-PRODUCT", *, controls_per_split=False):
    lookup = defaultdict(list)
    for leaf in catalog.leaves:
        lookup[leaf.rsplit("/", 1)[1]].append(leaf)
    produced = {split: [] for split in SPLITS}
    authored_counts = Counter()
    families = set(exclusions)
    with authored.open(encoding="utf-8", newline="") as stream:
        for number, row in enumerate(csv.reader(stream, delimiter="\t"), 1):
            split, identifier, language, form, name, description, encoded_attributes, rationale = row
            if split not in SPLITS or language not in LANGUAGES or form not in FORMATS:
                raise ValueError(f"Invalid split, language or format on source line {number}")
            options = lookup[identifier]
            if len(options) != 1 or not all((name, description, rationale)):
                raise ValueError(f"The authored label is ambiguous on source line {number}")
            leaf, = options
            family = leaf.rsplit("/", 1)[0]
            if family in families or language not in catalog.nodes[leaf]:
                raise ValueError(f"The authored catalog family is already registered on source line {number}")
            families.add(family)
            attributes = json.loads(encoded_attributes)
            if not isinstance(attributes, dict) or not all(isinstance(value, str) for value in attributes.values()):
                raise ValueError(f"Expected text attributes on source line {number}")
            base = len(produced[split]) + 1
            scenarios = [(name, description, attributes, leaf, rationale)]
            authored_counts[split] += 1
            control_ordinal = authored_counts[split] if controls_per_split else number
            if control_ordinal % 4 == 0:
                _, _, unspecified, reason, compatibility = COPY[language]
                scenarios.append((unspecified, reason, {compatibility: catalog.nodes[leaf][language]}, None,
                                  "The compatible host is stated and the supplied product remains unknown."))
            for index, (title, text, traits, expected, reason) in enumerate(scenarios, base):
                product_id = f"{case_prefix}-{split.upper()}-{index:03}"
                evidence = {"name": title, "description": text, "attributes": traits}
                encoded = json.dumps(evidence, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
                produced[split].append({
                    "id": product_id, "group": family, "catalog_family": family, "format": form,
                    "language": language, "segment": catalog.nodes[leaf.split("/", 1)[0]]["nl-NL"],
                    "source_profile": "independently-authored-dirtyinput-shaped",
                    "expected": expected, "label_status": "teacher_verified_synthetic",
                    "evidence_case": "sold_product" if expected else "compatibility_only",
                    "evidence_key": sha256(encoded).hexdigest(), "rationale": reason,
                    "input": {"ProductId": product_id, "Language": language, **evidence},
                })
    validate_split_groups(produced, lambda row: (row["group"], row["evidence_key"]))
    return produced


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--catalog", type=Path, required=True)
    args.add_argument("--output", type=Path, required=True)
    args.add_argument("--exclusions", type=Path)
    args.add_argument("--authored", type=Path, default=SOURCE)
    args.add_argument("--dataset-id", type=identifier, default=STEM)
    options = args.parse_args()
    catalog = Catalog(options.catalog)
    fingerprint = digest(options.catalog)
    inventory = (read_json(options.exclusions) if options.exclusions else
                 {"catalog_sha256": fingerprint, "families": sorted(excluded_families())})
    if inventory["catalog_sha256"] != fingerprint:
        raise ValueError("The family inventory belongs to a different catalog")
    prefix = "SYN-NATURAL-PRODUCT" if options.dataset_id == STEM else f"SYN-{options.dataset_id.upper()}"
    content = records(catalog, options.authored, inventory["families"], prefix)
    options.output.mkdir(parents=True, exist_ok=True)
    snapshot = options.output / f"{options.dataset_id}-excluded-families.json"
    write_json(snapshot, inventory)
    for split, rows in content.items():
        if not rows:
            raise ValueError(f"The authored {split} split is empty")
        destination = options.output / f"{options.dataset_id}-{split}.jsonl"
        with destination.open("x", encoding="utf-8") as output:
            for row in rows:
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
        manifest = {
            "id": destination.stem, "version": "1.0.0", "split": split, "records": len(rows),
            "record_count": len(rows), "eligible": sum(bool(row["expected"]) for row in rows),
            "groups": len({row["group"] for row in rows}), "families": len({row["group"] for row in rows}),
            "branches": len({row["segment"] for row in rows}), "catalog_version": catalog.version,
            "catalog_sha256": fingerprint, "sha256": digest(destination),
            "exclusions_sha256": digest(snapshot),
            "authored_source": {"path": options.authored.resolve().relative_to(ROOT).as_posix(),
                                "sha256": digest(options.authored)},
            "generator": {"path": Path(__file__).relative_to(ROOT).as_posix(), "sha256": digest(Path(__file__))},
            "breakdown": {key: dict(Counter(row[key] for row in rows))
                          for key in ("format", "language", "segment", "evidence_case")},
        }
        write_json(destination.with_suffix(".manifest.json"), manifest)
        print(split, manifest["records"], manifest["groups"], manifest["branches"])


if __name__ == "__main__":
    main()
