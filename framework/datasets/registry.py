"""Dataset manifests and explicit split isolation."""

from collections import defaultdict
import json

from framework.methodology.state import digest


def manifest(path, *, version, split, origin, license_name, retrieval, created_at, experiment=None):
    if split not in {"train", "development", "protected"}:
        raise ValueError(f"Unknown split: {split}")
    checksum = digest(path)
    return {
        "id": f"sha256:{checksum}", "sha256": checksum, "version": version,
        "split": split, "origin": origin, "license": license_name, "location": retrieval,
        "created_at": created_at, "experiment": experiment,
    }


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def validate_split_groups(splits, keys):
    """The task provides group and duplicate keys appropriate to its records."""
    assignments = defaultdict(set)
    for split, rows in splits.items():
        for row in rows:
            for key in keys(row):
                assignments[key].add(split)
    clashes = [key for key, partitions in assignments.items() if len(partitions) > 1]
    if clashes:
        raise ValueError(f"{len(clashes)} cross-split group or duplicate matches")
