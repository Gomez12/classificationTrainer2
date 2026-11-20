"""Publish audited and independently authored Golden Synthetic sold-role examples."""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path

from catalog_breadth_data import Catalog, LANGUAGES, TASK, registered_families
from framework.datasets.registry import read_jsonl, validate_split_groups
from framework.methodology.state import digest, write_json
from sold_configuration_data import STEM


REJECTED = {
    "10838/11541/11542": "The suggested single round punch is itself a centre-point set.",
    "4632/5870/405410": "A complete meeting stile kit contains matching parts, rather than two loose single parts.",
    "6129/6729/41927": "The generic decking parts were insufficient to establish a named mounting kit.",
    "9065/9868/54045": "The local label specifies a drawer block, which is not a box of separate drawers.",
    "10838/12152/12188": "The constructed set omitted a decisive quarter-inch connection specified in the label.",
}
SPLITS = ("development", "confirmation")
DATASET = "supplied-configuration-v1"


def authored(path, catalog):
    by_id = defaultdict(set)
    for leaf in catalog.leaves:
        by_id[leaf.rsplit("/", 1)[1]].add(leaf)
    parsed = []
    with path.open(encoding="utf-8", newline="") as stream:
        for number, row in enumerate(csv.DictReader(stream, delimiter="\t"), 1):
            locale = row["language"]
            if (row["split"] not in SPLITS or locale not in LANGUAGES or row["format"] not in {"xml", "json", "xlsx"}
                    or not all(row[key] for key in ("group", "title", "description", "rationale"))):
                raise ValueError(f"Missing role evidence or invalid source metadata at row {number}")
            leaf = None
            if row["level4_id"] != "-":
                options = by_id[row["level4_id"]]
                if len(options) != 1:
                    raise ValueError(f"Invalid classification leaf at row {number}")
                leaf = next(iter(options))
                if locale not in catalog.nodes[leaf]:
                    raise ValueError(f"No catalog label for source language at row {number}")
            flags = json.loads(row["attributes"])
            if not isinstance(flags, dict) or any(not str(key) or not isinstance(value, str)
                                                  or not value for key, value in flags.items()):
                raise ValueError(f"Invalid structured fields at row {number}")
            rid = f"GS-SUPPLIED-ROLE-V1-{number:04}"
            evidence = (row["title"], row["description"], flags)
            key = sha256(json.dumps(evidence, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
            parsed.append({
                "split": row["split"], "id": rid, "group": row["group"], "expected": leaf,
                "catalog_family": leaf.rsplit("/", 1)[0] if leaf else None, "language": locale,
                "format": row["format"], "source_profile": "teacher-authored-complete-supply-contrasts",
                "evidence_case": "complete_supply" if leaf else "unresolved_contents", "evidence_key": key,
                "label_status": "synthetic", "rationale": row["rationale"],
                "input": {"ProductId": rid, "Language": locale, "name": row["title"],
                          "description": row["description"], "attributes": flags},
            })
    return parsed


def publish(source, generated, catalog_path, directory):
    catalog = Catalog(catalog_path)
    paths = {name: directory / f"{DATASET}-{name}.jsonl" for name in SPLITS}
    protected = registered_families(paths)
    added = authored(source, catalog)
    groups = {}
    originals = {}
    for split in SPLITS:
        original = generated / f"{STEM}-{split}.jsonl"
        originals[split] = digest(original)
        approved = [row for row in read_jsonl(original) if row["group"] not in REJECTED]
        current = [row for row in added if row["split"] == split]
        for row in [*approved, *current]:
            path = row["expected"]
            if path and (path.rsplit("/", 1)[0] in protected or path not in catalog.leaves):
                raise ValueError(f"Protected or invalid family at {row['id']}")
        groups[split] = approved + current
    validate_split_groups(groups, lambda row: tuple(key for key in
                          (row["group"], row["evidence_key"], row.get("catalog_family")) if key))
    for split, rows in groups.items():
        if len(rows) != len({row["evidence_key"] for row in rows}) or not rows:
            raise ValueError(f"Empty or repeated {split} examples")
        path = paths[split]
        payload = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        if path.is_file() and path.read_text(encoding="utf-8") != payload:
            raise FileExistsError(f"Cannot alter a published corpus at {path}")
        path.write_text(payload, encoding="utf-8")
        families = {row["catalog_family"] for row in rows if row.get("catalog_family")}
        write_json(path.with_suffix(".manifest.json"), {
            "id": path.stem, "version": "1.0.0", "split": split, "status": "frozen",
            "sha256": digest(path), "catalog_version": catalog.version, "catalog_sha256": digest(catalog_path),
            "records": len(rows), "eligible": sum(bool(row["expected"]) for row in rows),
            "groups": len({row["group"] for row in rows}), "families": len(families),
            "branches": len({value.split("/")[0] for value in families}),
            "source": {"file": source.relative_to(TASK).as_posix(), "sha256": digest(source)},
            "generator_sha256": digest(Path(__file__)), "generated_draft_sha256": originals[split],
            "rejected_draft_groups": REJECTED,
            "breakdown": {field: dict(Counter(row[field] for row in rows))
                          for field in ("language", "format", "evidence_case")},
            "limitations": "Focused fictional contrasts. Use independent supplier evidence for real-world accuracy.",
        })
        print(split, len(rows), len(families), digest(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generated", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, required=True)
    args = parser.parse_args()
    publish(TASK / "experiments/candidates/sold-role-expansion-v1.tsv", args.generated, args.catalog,
            TASK / "datasets/checkdata/goldensynthetic")


if __name__ == "__main__":
    main()
