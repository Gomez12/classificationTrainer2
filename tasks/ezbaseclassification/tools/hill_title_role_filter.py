"""Prepare a bounded comparison of differently identified supplied and reference-only items."""

import argparse
from collections import Counter
from pathlib import Path
import sys
from time import monotonic

from breadth_datasets import folding
from breadth_retrieval import normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_model import assert_inputs
from hill_reference_roles import DESCRIPTION_FIELDS, SENTENCE_BOUNDARY, SUPPLY_FIELDS, is_reference_only
from teacher import CATALOG, FOLDER, RELEASE, update_current


class TitleReferenceFilter:
    """Use only exact item names and remove one explicit, distinctly named excluded clause."""

    def __init__(self, catalog, named_fields, normalize_name):
        self.names = {leaf: {normalize_name(label) for label in catalog.nodes[leaf].values()}
                      for leaf in catalog.leaves}
        self.named_fields = named_fields
        self.normalize_name = normalize_name

    def __call__(self, evidence, menu):
        titles, _ = self.named_fields(evidence)
        if len(titles) != 1:
            return evidence
        title = next(iter(titles))
        supplied = [leaf for leaf in menu if title in self.names[leaf]]
        if len(supplied) != 1:
            return evidence
        parts = evidence.split(" | ")
        sections = [part.partition(": ") for part in parts]
        if any(separator and folding(key) in SUPPLY_FIELDS for key, separator, _ in sections):
            return evidence
        for index, (key, separator, value) in enumerate(sections):
            if not separator or folding(key) not in DESCRIPTION_FIELDS:
                continue
            sentences = SENTENCE_BOUNDARY.split(value)
            excluded = [i for i, sentence in enumerate(sentences) if is_reference_only(sentence)]
            if len(excluded) != 1:
                continue
            position = excluded[0]
            _, marker, name = sentences[position].partition(": ")
            if not marker:
                continue
            reference = self.normalize_name(name)
            excluded_options = [leaf for leaf in menu if reference in self.names[leaf]]
            if len(excluded_options) != 1 or excluded_options == supplied:
                continue
            del sentences[position]
            replacement = [f"{key}: {' '.join(sentences)}"] if sentences else []
            return " | ".join(parts[:index] + replacement + parts[index + 1:])
        return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog
    from runtime.product_names import named_fields, normalized_name

    catalog = Catalog(CATALOG)
    remove_reference = TitleReferenceFilter(catalog, named_fields, normalized_name)
    rows = list(normalized_rows(config["panel"]))
    menus = {row["id"]: row["menus"][config["retrieval_policy"]] for row in normalized_rows(config["menus"])}
    if len(rows) != len(menus) or {row["id"] for row in rows} != menus.keys():
        raise ValueError("The protected records and menus must have the same identities")
    metrics = Counter()
    changed = []
    updated = []
    for row in rows:
        evidence = remove_reference(row["evidence"], menus[row["id"]])
        if evidence != row["evidence"]:
            changed.append(row["id"])
            metrics[row["scope_evidence"]] += 1
        updated.append({**row, "evidence": evidence})
    output = FOLDER / f"{config['id']}.json"
    result = {"panel": persist(output.with_name(output.stem + "-evidence.jsonl.gz"), updated),
              "changed": changed, "counts": metrics, "original": config["panel"],
              "seconds": monotonic() - started}
    write_json(output, result)
    update_current(phase=f"Prepared a title-anchored role comparison for {len(changed)} records",
                   hill_metrics={"records": len(rows), "changed explicit references": len(changed)},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)},
                   device="cpu")


if __name__ == "__main__":
    main()
