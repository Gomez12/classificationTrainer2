"""Register targeted multilingual workwear confirmation cases."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path

from catalog_breadth_data import Catalog, LANGUAGES, ROOT, TASK
from framework.datasets.registry import read_jsonl, validate_split_groups
from framework.methodology.state import digest, write_json


DATA = TASK / "datasets"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", type=int, default=1)
    revision = parser.parse_args().revision
    if revision < 1:
        parser.error("The dataset revision must be positive")
    suffix = "" if revision == 1 else f"-v{revision}"
    source = TASK / f"experiments/candidates/workwear-locales-holdout{suffix}.tsv"
    output = DATA / f"checkdata/goldensynthetic/localized-workwear-confirmation-v{revision}.jsonl"
    catalog_path = next((TASK / "references/catalogs").glob("*.json.gz"))
    catalog = Catalog(catalog_path)
    by_id = {}
    for path in catalog.leaves:
        by_id.setdefault(path.rsplit("/", 1)[1], []).append(path)
    records = []
    with source.open(encoding="utf-8", newline="") as stream:
        for number, row in enumerate(csv.reader(stream, delimiter="\t"), 1):
            identifier, locale, title, detail, material_field, material, extra = row
            if locale not in LANGUAGES or not all((title, detail, material_field, material)):
                raise ValueError(f"Invalid workwear scenario in row {number}")
            leaf = None
            if identifier != "-":
                choices = by_id[identifier]
                if len(choices) != 1 or not choices[0].startswith("7819/7830/"):
                    raise ValueError(f"Invalid workwear leaf in row {number}")
                leaf = choices[0]
            attributes = {material_field: material}
            if extra:
                key, marker, value = extra.partition("=")
                if not marker or not value or key in attributes:
                    raise ValueError(f"Invalid export field in row {number}")
                attributes[key] = value
            product_id = f"GS-WORKWEAR-LOCALES-{revision:03d}-{number:03d}"
            evidence_key = sha256(json.dumps((title, detail, attributes), ensure_ascii=False,
                                            sort_keys=True).encode()).hexdigest()
            records.append({
                "id": product_id, "group": product_id, "expected": leaf,
                "catalog_family": leaf.rsplit("/", 1)[0] if leaf else None,
                "segment": "workwear", "language": locale, "source_profile": "teacher-authored-multilingual-workwear",
                "format": "xlsx" if locale == "nl-NL" else "xml" if number % 3 else "json",
                "label_status": "synthetic", "evidence_key": evidence_key,
                "evidence_case": "explicit_material" if leaf else "unsupported_role_or_variant",
                "input": {"ProductId": product_id, "Language": locale, "name": title,
                          "description": detail, "attributes": attributes},
            })
    if len({row["evidence_key"] for row in records}) != len(records):
        raise ValueError("Confirmation scenarios contain duplicate evidence")
    baseline = [row for path in (DATA / "syntheticdata").glob("*.jsonl") for row in read_jsonl(path)]
    validate_split_groups({"training": baseline, "confirmation": records},
                          lambda row: tuple(key for key in (row.get("group"), row.get("evidence_key")) if key))
    content = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records)
    manifest = output.with_suffix(".manifest.json")
    if output.exists() and output.read_text(encoding="utf-8") != content:
        raise ValueError("Frozen workwear confirmation contents would change")
    if output.exists() and manifest.is_file():
        print(len(records), digest(output))
        return
    output.write_text(content, encoding="utf-8")
    write_json(manifest, {
        "dataset_id": output.stem, "version": f"{revision}.0.0", "split": "confirmation", "status": "frozen",
        "catalog_version": catalog.version, "catalog_sha256": digest(catalog_path), "sha256": digest(output),
        "generator": {"path": Path(__file__).relative_to(ROOT).as_posix(), "sha256": digest(Path(__file__))},
        "source": {"path": source.relative_to(TASK).as_posix(), "sha256": digest(source)},
        "origin_session": "teacher-broad-20261119", "records": len(records),
        "eligible": sum(row["expected"] is not None for row in records),
        "groups": len({row["group"] for row in records}),
        "families": len({row["catalog_family"] for row in records if row["catalog_family"]}),
        "distribution": {field: dict(Counter(row[field] for row in records))
                         for field in ("language", "format", "evidence_case")},
        "purpose": "Fictional cross-language articles for confirmation of localized exact fabric and sold-item evidence. "
                   "This focused panel includes in-family variants and cannot estimate general classification quality.",
    })
    print(len(records), digest(output))


if __name__ == "__main__":
    main()
