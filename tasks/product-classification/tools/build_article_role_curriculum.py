"""Freeze a leakage-audited curriculum for supervised article classification."""

import argparse
from collections import Counter
import json
from pathlib import Path

from catalog_breadth_data import TASK
from framework.datasets.registry import read_jsonl, validate_split_groups
from framework.methodology.state import digest, read_json, write_json


PARENTS = (
    "catalog-and-natural-roles-v3-train.jsonl",
    "catalog-article-series-v1-training.jsonl",
    "catalog-article-role-v2-training.jsonl",
)
FORMATS = {"json", "xml", "xlsx", "zip"}
RECORD_FIELDS = {"name", "description", "attributes"}


def keys(row):
    identifiers = {row.get("group"), row.get("evidence_key"), row.get("catalog_family")}
    identifiers.update(row.get("catalog_families", ()))
    if expected := row.get("expected"):
        identifiers.add(expected.rsplit("/", 1)[0])
    return identifiers - {None}


def protected_rows():
    for name in ("goldensynthetic", "golden"):
        for path in sorted((TASK / "datasets/checkdata" / name).glob("*.jsonl")):
            yield from read_jsonl(path)
    for path in sorted((TASK / "experiments/candidates/native").glob("*.json")):
        yield from read_json(path)["records"].values()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--inventory", type=Path, help="Reproduce the exact selection from an existing manifest")
    args = parser.parse_args()
    stored = read_json(args.inventory) if args.inventory else None
    catalog_hash = digest(args.catalog)
    if stored and stored["catalog_sha256"] != catalog_hash:
        raise ValueError("The original curriculum requires the same catalog revision")
    reserved = list(protected_rows())
    blocked = set().union(*(keys(row) for row in reserved))
    captured = set(stored["record_ids"]) if stored else None
    inventory = {}
    counters = Counter()
    rows, evidence = [], set()
    for offset, name in enumerate(PARENTS):
        path = TASK / "datasets/syntheticdata" / name
        descriptor = read_json(path.with_suffix(".manifest.json"))
        fingerprint = digest(path)
        if descriptor["split"] not in {"train", "training"} or descriptor["sha256"] != fingerprint:
            raise ValueError(f"Parent training split differs from its manifest: {name}")
        inventory[name] = fingerprint
        if stored and fingerprint != stored["parents"][name]:
            raise ValueError(f"Parent training split differs from the saved curriculum: {name}")
        for row in read_jsonl(path):
            if row["label_status"] != "synthetic":
                raise ValueError("Only synthetic training records are permitted")
            if not offset and row.get("source_profile") != "teacher-authored-natural-training":
                continue
            if row.get("format") not in FORMATS or RECORD_FIELDS - row["input"].keys():
                counters["unserializable"] += 1
                continue
            if captured is not None and row["id"] not in captured:
                continue
            if keys(row) & blocked:
                if captured is not None:
                    raise ValueError("Later protected references overlap this experimental training inventory")
                counters["reserved"] += 1
                continue
            if row["evidence_key"] in evidence:
                counters["duplicate_evidence"] += 1
                continue
            evidence.add(row["evidence_key"])
            rows.append(row)
    validate_split_groups({"training": rows, "protected": reserved}, keys)
    identities = [row["id"] for row in rows]
    if not rows or len(identities) != len(set(identities)) or (stored and stored["record_ids"] != identities):
        raise ValueError("The curriculum must contain the selected unique synthetic article records")
    with args.output.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    write_json(args.output.with_suffix(".manifest.json"), {
        "id": args.output.stem, "version": "1.0.0", "split": "train",
        "sha256": digest(args.output), "catalog_sha256": catalog_hash, "parents": inventory,
        "generator_sha256": digest(Path(__file__)), "record_ids": identities,
        "records": len(rows), "groups": len({row["group"] for row in rows}),
        "eligible": sum(bool(row.get("expected")) for row in rows),
        "composition": dict(Counter(row["source_profile"] for row in rows)),
        "languages": dict(Counter(row["language"] for row in rows)),
        "formats": dict(Counter(row["format"] for row in rows)),
        "exclusions": dict(counters), "reserved_keys": len(blocked),
    })


if __name__ == "__main__":
    main()
