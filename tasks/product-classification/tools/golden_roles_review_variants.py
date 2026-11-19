"""Rebuild review controls with independently worded evidence and frozen positives."""

import csv
from hashlib import sha256
import json
from pathlib import Path

from catalog_breadth_data import ROOT, TASK
from framework.datasets.registry import read_jsonl, validate_split_groups
from framework.methodology.state import digest, read_json, write_json


DATA = TASK / "datasets"
FOLDER = DATA / "checkdata/goldensynthetic"
PARENT = FOLDER / "natural-role-confirmation-v4.jsonl"
PARENT_SHA256 = "fb33c74cf40b3f9b535cced1dc25d4db11acff5a7368770065737d507dcaf226"
SOURCE = TASK / "experiments/candidates/golden-roles-v4.1-review.tsv"
DESTINATION = FOLDER / "natural-role-confirmation-v4.1.jsonl"
EVIDENCE_FIELDS = {"nl-NL": "Leveringsregel", "en": "Order context", "fr": "Contexte commande",
                   "de": "Lieferkontext"}


def main():
    if digest(PARENT) != PARENT_SHA256:
        raise ValueError("The original confirmation panel checksum changed")
    metadata = read_json(PARENT.with_suffix(".manifest.json"))
    data = read_jsonl(PARENT)
    with SOURCE.open(encoding="utf-8", newline="") as sample:
        rows = list(csv.reader(sample, delimiter="\t"))
    replacements = {f"GS-ROLE-V4-{number}-REVIEW": (language, name, description, context)
                    for number, language, name, description, context in rows}
    if (len(rows) != len(replacements)
            or set(replacements) != {row["id"] for row in data if row["expected"] is None}):
        raise ValueError("The replacement file must cover every original review case exactly once")
    for row in data:
        if row["expected"] is not None:
            continue
        language, name, description, context = replacements[row["id"]]
        if language != row["language"] or not all((name, description, context)):
            raise ValueError("A replacement must preserve its language and include evidence")
        attributes = {EVIDENCE_FIELDS[language]: context}
        row["id"] = row["id"].replace("GS-ROLE-V4-", "GS-ROLE-V4.1-")
        row["input"] = {"ProductId": row["id"], "Language": language, "name": name,
                        "description": description, "attributes": attributes}
        row["evidence_key"] = sha256(json.dumps((name, description, attributes), ensure_ascii=False,
                                                sort_keys=True).encode()).hexdigest()
        row["rationale"] = "The supplied item or exact commercial variant cannot be identified reliably."
        row["evidence_case"] = "insufficient_or_conflicting_supplier_evidence"
    current_training = [row for path in (DATA / "syntheticdata").glob("*.jsonl") for row in read_jsonl(path)]
    validate_split_groups({"train": current_training, "confirmation": data},
                          lambda r: tuple(key for key in (r.get("group"), r.get("evidence_key")) if key))
    serialized = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in data)
    if DESTINATION.exists() and DESTINATION.read_text(encoding="utf-8") != serialized:
        raise ValueError("The frozen revised panel would change")
    DESTINATION.write_text(serialized, encoding="utf-8")
    metadata.update(dataset_id=DESTINATION.stem, version="4.1.0", sha256=digest(DESTINATION), parent={
        "path": PARENT.relative_to(TASK).as_posix(), "sha256": PARENT_SHA256},
        generator={"path": Path(__file__).relative_to(ROOT).as_posix(), "sha256": digest(Path(__file__))},
        review_source={"path": SOURCE.relative_to(TASK).as_posix(), "sha256": digest(SOURCE)},
        limitations="The revised review controls use independent wording and heterogeneous insufficiency patterns. "
                    "Carry-over positives were not evaluated in the original draft. Report synthetic results as synthetic.")
    metadata["breakdown"]["evidence_case"] = {
        "supplied_item_and_related_article": metadata["eligible"],
        "insufficient_or_conflicting_supplier_evidence": len(replacements),
    }
    write_json(DESTINATION.with_suffix(".manifest.json"), metadata)
    print(DESTINATION, digest(DESTINATION), len(data), len(replacements))


if __name__ == "__main__":
    main()
