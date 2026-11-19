"""Register new multilingual synthetic training roles and preserve split isolation."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path

from catalog_breadth_data import Catalog, COPY, LANGUAGES, ROOT, TASK, registered_families
from framework.datasets.registry import read_jsonl, validate_split_groups
from framework.methodology.state import digest, read_json, write_json


STEM = "catalog-and-natural-roles-v3-train"
DATA = TASK / "datasets"
SOURCE = TASK / "experiments/candidates/natural-roles-v3.tsv"
PARENT = DATA / "syntheticdata/catalog-and-natural-roles-v2-train.jsonl"
DESTINATION = DATA / "syntheticdata" / f"{STEM}.jsonl"


def parent_family(row):
    return row.get("catalog_family") or (row["expected"].rsplit("/", 1)[0] if row.get("expected") else None)


def example(catalog, path, ordinal, scenario, counterexample=False):
    language, name, description, reference = scenario
    family = path.rsplit("/", 1)[0]
    branch = path.split("/", 1)[0]
    _, _, unknown, reason, compatibility = COPY[language]
    if counterexample:
        name, description, reference = unknown, reason, catalog.nodes[path][language]
    attributes = {compatibility: reference}
    identifier = f"SYN-ROLE-V3-{ordinal:03d}" + ("-REVIEW" if counterexample else "")
    expected = None if counterexample else path
    form = "json" if ordinal % 3 == 0 else "xlsx" if language == "nl-NL" and ordinal % 3 == 1 else "xml"
    return {
        "id": identifier, "group": family, "catalog_family": family, "format": form,
        "language": language, "segment": catalog.nodes[branch]["nl-NL"],
        "source_profile": "teacher-authored-natural-training", "label_status": "synthetic",
        "evidence_case": "compatibility_only" if counterexample else "supplied_item_and_related_article",
        "evidence_key": sha256(json.dumps((name, description, attributes), ensure_ascii=False,
                                         sort_keys=True).encode()).hexdigest(),
        "input": {"ProductId": identifier, "Language": language, "name": name,
                  "description": description, "attributes": attributes},
        "expected": expected,
        "rationale": ("A related compatible product is named, while the supplied item is unspecified."
                      if counterexample else "Teacher-authored supplied item, function and stated variant support the pinned leaf."),
    }


def scenarios(catalog, reserved):
    by_id = {}
    for path in catalog.leaves:
        by_id.setdefault(path.rsplit("/", 1)[1], []).append(path)
    records = []
    used = set()
    with SOURCE.open(encoding="utf-8", newline="") as stream:
        for ordinal, (identifier, *scenario) in enumerate(csv.reader(stream, delimiter="\t"), 1):
            options = by_id.get(identifier, ())
            if len(options) != 1 or len(scenario) != 4 or scenario[0] not in LANGUAGES or not all(scenario):
                raise ValueError(f"Invalid or ambiguous authored scenario at line {ordinal}")
            path = options[0]
            family = path.rsplit("/", 1)[0]
            if family in used or family in reserved:
                raise ValueError(f"The authored scenario at line {ordinal} overlaps a registered family")
            used.add(family)
            records.append(example(catalog, path, ordinal, scenario))
            if ordinal % 5 == 0:
                records.append(example(catalog, path, ordinal, scenario, True))
    return records


def main():
    command = argparse.ArgumentParser(description=__doc__)
    command.add_argument("--catalog", type=Path, required=True)
    args = command.parse_args()
    catalog = Catalog(args.catalog)
    evaluation = [row for directory in ("goldensynthetic", "golden")
                  for file in (DATA / "checkdata" / directory).glob("*.jsonl")
                  if "replay" not in file.stem for row in read_jsonl(file)]
    native = [row for file in (TASK / "experiments/candidates/native").glob("*.json")
              for row in read_json(file)["records"].values()]
    reserved = {family for row in evaluation + native if (family := parent_family(row))}
    parent_rows = read_jsonl(PARENT)
    retained = [row for row in parent_rows if parent_family(row) not in reserved]
    authored = scenarios(catalog, registered_families({"output": DESTINATION}))
    rows = retained + authored
    validate_split_groups({"train": rows, "evaluation": evaluation},
                          lambda row: tuple(key for key in (row.get("group"), row.get("evidence_key")) if key))
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("The training inventory contains duplicate product identifiers")
    data = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    if DESTINATION.exists() and DESTINATION.read_text(encoding="utf-8") != data:
        raise ValueError("The published training inventory would change")
    DESTINATION.write_text(data, encoding="utf-8")
    manifest = {
        "dataset_id": STEM, "version": "3.0.0", "split": "train", "origin_session": "teacher-broad-20261119",
        "catalog_version": catalog.version, "catalog_sha256": digest(args.catalog), "sha256": digest(DESTINATION),
        "generator": {"path": Path(__file__).relative_to(ROOT).as_posix(), "sha256": digest(Path(__file__))},
        "parent": {"path": PARENT.relative_to(TASK).as_posix(), "sha256": digest(PARENT)},
        "authored_source": {"path": SOURCE.relative_to(TASK).as_posix(), "sha256": digest(SOURCE)},
        "retained_parent_records": len(retained), "excluded_parent_records": len(parent_rows) - len(retained),
        "records": len(rows), "groups": len({row["group"] for row in rows}),
        "eligible": sum(row["expected"] is not None for row in rows),
        "new_authored_records": len(authored), "new_authored_families": len({row["group"] for row in authored}),
        "new_authored_branches": len({row["segment"] for row in authored}),
        "language_counts": dict(Counter(row["language"] for row in authored)),
        "format_counts": dict(Counter(row["format"] for row in authored)),
        "source_policy": "Fictional independently authored products apply format and compatibility patterns observed in supplier data.",
        "limitations": "The added records are synthetic training examples. Their quality does not establish real-source accuracy.",
    }
    write_json(DESTINATION.with_suffix(".manifest.json"), manifest)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
