"""Load an archived prediction arm for like-for-like regression measurement."""

from pathlib import Path

from framework.datasets.registry import read_jsonl
from framework.methodology.state import digest, read_json


def read_recorded_reference(task, descriptor, dataset, catalog):
    name = descriptor["file"]
    if Path(name).name != name or Path(name).suffix != ".jsonl":
        raise ValueError("Invalid recorded reference filename")
    source = task / "experiments/evaluations" / name
    metadata = read_json(source.with_suffix(".manifest.json"))
    if not (digest(source) == descriptor["sha256"] == metadata["sha256"]
            and descriptor["release_id"] == metadata["release_id"]
            and digest(dataset) == metadata["dataset_sha256"]
            and catalog.version == metadata["catalog_release"]):
        raise ValueError("Recorded reference, release, dataset or catalog differs from its fingerprint")
    rows = read_jsonl(source)
    indexed = {row["key"]: row for row in rows}
    if len(indexed) != len(rows) or len(rows) != metadata["records"]:
        raise ValueError("Recorded reference has duplicate or incomplete predictions")
    if any(row["prediction"] and row["prediction"] not in catalog.nodes for row in rows):
        raise ValueError("A recorded reference prediction is outside the active catalog")
    return indexed
