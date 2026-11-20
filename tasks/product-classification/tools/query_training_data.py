"""Pin a query curriculum with the latest native evaluation families removed."""

from collections import Counter
import json
from pathlib import Path

from catalog_breadth_data import ROOT, TASK
from framework.datasets.registry import read_jsonl
from framework.methodology.state import digest, read_json, write_json
from train import training_inventory


STEM = "natural-role-query-v1-train"
DATA = TASK / "datasets/syntheticdata"
PARENT = DATA / "catalog-and-natural-roles-v3-train.jsonl"
DESTINATION = DATA / f"{STEM}.jsonl"


def main():
    reviews = tuple(sorted((TASK / "experiments/candidates/native").glob("*.json")))
    excluded = {path.rsplit("/", 1)[0] for review in reviews for row in read_json(review)["records"].values()
                if (path := row["expected"])}
    parent = read_jsonl(PARENT)
    retained = []
    for row in parent:
        family = row.get("catalog_family")
        if not family and row["expected"]:
            family = row["expected"].rsplit("/", 1)[0]
        if family not in excluded and row["group"] not in excluded:
            retained.append(row)
    content = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in retained)
    if DESTINATION.exists() and content != DESTINATION.read_text(encoding="utf-8"):
        raise ValueError("The frozen query-training dataset would change")
    DESTINATION.write_text(content, encoding="utf-8")
    metadata = {
        "dataset_id": STEM, "version": "1.0.0", "split": "train", "sha256": digest(DESTINATION),
        "origin_session": "teacher-broad-20261119", "records": len(retained), "removed": len(parent) - len(retained),
        "groups": len({row["group"] for row in retained}),
        "language_counts": dict(Counter(row["language"] for row in retained)),
        "generator": {"path": Path(__file__).relative_to(ROOT).as_posix(), "sha256": digest(Path(__file__))},
        "parent": {"path": PARENT.relative_to(TASK).as_posix(), "sha256": digest(PARENT)},
        "excluded_provisional_review_fingerprints": {path.relative_to(TASK).as_posix(): digest(path) for path in reviews},
        "purpose": "Use synthetic evidence and official label phrases to train sold-item query generation. "
                   "Keep every current native evaluation family excluded.",
    }
    write_json(DESTINATION.with_suffix(".manifest.json"), metadata)
    training_inventory(DESTINATION)
    print(metadata["sha256"], metadata["records"], metadata["removed"], metadata["groups"])


if __name__ == "__main__":
    main()
