"""Freeze independently authored multilingual Golden Synthetic scenarios."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

from catalog_breadth_data import Catalog, LANGUAGES, ROOT, TASK, registered_families
from framework.datasets.registry import read_jsonl, validate_split_groups
from framework.methodology.state import digest, write_json
from natural_roles_data import example


STEM = "natural-role-confirmation-v4"
DATA = TASK / "datasets"
SOURCE = TASK / "experiments/candidates/golden-roles-v4.tsv"
DESTINATION = DATA / "checkdata/goldensynthetic" / f"{STEM}.jsonl"


def assemble(catalog):
    reserved = registered_families({"confirmation": DESTINATION})
    ids = {}
    for leaf in catalog.leaves:
        ids.setdefault(leaf.rsplit("/", 1)[1], []).append(leaf)
    records = []
    used = set()
    by_language = Counter()
    with SOURCE.open(encoding="utf-8", newline="") as stream:
        for ordinal, (identifier, *scenario) in enumerate(csv.reader(stream, delimiter="\t"), 1):
            options = ids.get(identifier, ())
            if len(options) != 1 or len(scenario) != 4 or scenario[0] not in LANGUAGES or not all(scenario):
                raise ValueError(f"Invalid or ambiguous confirmation scenario at line {ordinal}")
            path = options[0]
            family = path.rsplit("/", 1)[0]
            if family in reserved or family in used:
                raise ValueError(f"The confirmation scenario at line {ordinal} overlaps a registered family")
            used.add(family)
            language = scenario[0]
            spacing = 5 if language == "fr" else 4
            outcomes = (False, True) if by_language[language] % spacing == 0 else (False,)
            by_language[language] += 1
            for counterexample in outcomes:
                row = example(catalog, path, ordinal, scenario, counterexample)
                row["id"] = row["id"].replace("SYN-ROLE-V3", "GS-ROLE-V4")
                row["input"]["ProductId"] = row["id"]
                row["source_profile"] = "teacher-authored-natural-confirmation"
                records.append(row)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    args = parser.parse_args()
    catalog = Catalog(args.catalog)
    rows = assemble(catalog)
    training = [row for path in (DATA / "syntheticdata").glob("*.jsonl") for row in read_jsonl(path)]
    validate_split_groups({"train": training, "confirmation": rows},
                          lambda row: tuple(key for key in (row.get("group"), row.get("evidence_key")) if key))
    if len({row["evidence_key"] for row in rows}) != len(rows):
        raise ValueError("The confirmation inventory contains duplicate product evidence")
    serialized = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    if DESTINATION.exists() and serialized != DESTINATION.read_text(encoding="utf-8"):
        raise ValueError("The published confirmation snapshot would change")
    DESTINATION.write_text(serialized, encoding="utf-8")
    write_json(DESTINATION.with_suffix(".manifest.json"), {
        "dataset_id": STEM, "version": "4.0.0", "split": "confirmation", "status": "frozen",
        "origin_session": "teacher-broad-20261119", "catalog_version": catalog.version,
        "catalog_sha256": digest(args.catalog), "sha256": digest(DESTINATION),
        "generator": {"path": Path(__file__).relative_to(ROOT).as_posix(), "sha256": digest(Path(__file__))},
        "authored_source": {"path": SOURCE.relative_to(TASK).as_posix(), "sha256": digest(SOURCE)},
        "records": len(rows), "eligible": sum(row["expected"] is not None for row in rows),
        "groups": len({row["group"] for row in rows}), "branches": len({row["segment"] for row in rows}),
        "breakdown": {field: dict(Counter(row[field] for row in rows))
                      for field in ("language", "format", "segment", "evidence_case")},
        "source_policy": "Independently authored fictional products with catalog and split checks.",
        "limitations": "Synthetic confirmation across group-diverse supplied items and review controls. Do not use as real-world accuracy or train on these cases.",
    })
    print(DESTINATION, digest(DESTINATION), len(rows))


if __name__ == "__main__":
    main()
