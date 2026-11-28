"""Reconcile explicit Dutch ifm product-name and model fields across export editions."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys
from time import monotonic
from unittest.mock import patch

from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_bmecat_feature_inventory import FEATURE_GROUPS, FEATURE_NAMES, FEATURE_VALUES
from hill_model import assert_inputs
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.catalog_evidence import literal
from teacher import FOLDER, RELEASE, update_current


SOURCE_FIELDS = ("Produkt Name", "Produkt Typ")


def product_features(element, reader):
    fields = defaultdict(set)
    for group in element.iter():
        if reader.name(group) not in FEATURE_GROUPS:
            continue
        for feature in group:
            if reader.name(feature) != "FEATURE":
                continue
            names = {reader.text(part) for part in feature if reader.name(part) in FEATURE_NAMES}
            if len(names) != 1:
                continue
            label, = names
            if label in SOURCE_FIELDS:
                fields[label].update(value for part in feature if reader.name(part) in FEATURE_VALUES
                                     and (value := reader.text(part)))
    return {name: sorted(values) for name, values in fields.items()}


def indexed_products(path, reader):
    parse_product = reader.bmecat_record

    def extract(element, source, offset, metadata):
        article = parse_product(element, source, offset, metadata)
        title = next((part.removeprefix("Name: ") for part in article.evidence.split(" | ")
                      if part.startswith("Name: ")), "")
        return article.product_id, {"short_title": title, "language": article.language,
                                    "location": article.location, "fields": product_features(element, reader)}

    indexed = {}
    with patch.object(reader, "bmecat_record", extract):
        for key, record in reader.bmecat_records(path, {}):
            if not key or key in indexed:
                raise ValueError(f"Missing or repeated product identity in {path.name}")
            indexed[key] = record
    return indexed


def reconcile(sources):
    first, *others = sources.values()
    if any(first.keys() != index.keys() for index in others):
        raise ValueError("The Dutch source editions no longer share the same exact article identifiers")
    for key, original in first.items():
        records = [original, *(index[key] for index in others)]
        consensus = {}
        for field in SOURCE_FIELDS:
            values = [record["fields"].get(field, []) for record in records]
            if len(values[0]) == 1 and all(len(value) == 1 and literal(value[0]) == literal(values[0][0])
                                           for value in values):
                consensus[field] = values[0][0]
        title = original["short_title"]
        roles = {field: ("matches short title" if literal(value) == literal(title) else
                         "contained in short title" if literal(value) in literal(title) else "adds field text")
                 for field, value in consensus.items()}
        yield {"product_id": key, "articles": {source: record for source, record in zip(sources, records, strict=True)},
               "consensus": consensus, "relation_to_reference_title": roles}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    sys.path.insert(0, str(RELEASE))
    from tasks.ezbaseclassification.deliverables.agenttrained.runtime import downloaded_supplier

    sources = {name: indexed_products(ROOT / value, downloaded_supplier) for name, value in config["sources"].items()}
    rows = list(reconcile(sources))
    if len(rows) != config["expected_groups"]:
        raise ValueError("Reconciliation does not reproduce the independently recorded article count")
    counts = Counter()
    names = Counter()
    for row in rows:
        for field in SOURCE_FIELDS:
            if field in row["consensus"]:
                counts[f"{field}: all editions agree"] += 1
                counts[f"{field}: {row['relation_to_reference_title'][field]}"] += 1
            else:
                state = "unresolved" if any(field in article["fields"] for article in row["articles"].values()) else "absent"
                counts[f"{field}: {state}"] += 1
        if name := row["consensus"].get("Produkt Name"):
            names[name] += 1
    panel = persist(FOLDER / f"{config['id']}.jsonl.gz", rows)
    report = FOLDER / f"{config['id']}.json"
    write_json(report, {"matched_article_groups": len(rows), "source_files": config["sources"], "counts": counts,
                        "top_repeated_product_names": dict(names.most_common(35)), "distinct_product_names": len(names),
                        "rows": panel, "training_eligible": False, "seconds": monotonic() - started})
    update_current(phase=f"Reconciled product name fields on {len(rows)} Dutch ifm identifiers across three editions",
                   hill_metrics=dict(counts), provenance={"path": report.relative_to(ROOT).as_posix(),
                                                        "sha256": digest(report)}, device="cpu")


if __name__ == "__main__":
    main()
