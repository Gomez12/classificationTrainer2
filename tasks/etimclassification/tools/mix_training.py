"""Assemble the protected-safe wide continuation curriculum and frozen natural menu."""

from collections import Counter
from hashlib import file_digest
import json
from random import Random
import re

from runtime.decisions import CHOICES, UNKNOWN, class_prompt
from tools.prepare_cases import ARTIFACTS, read_rows, write_rows


def checksum(name):
    with (ARTIFACTS / (name + ".jsonl")).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def main():
    original = read_rows("train.jsonl")
    generated = read_rows("etim-hour-20261202-10-generate-paraphrases-generated.jsonl")
    augmented = read_rows("etim-hour-20261202-10-generate-paraphrases-cases.jsonl")
    suspicious = re.compile(r"je nach anwendung|depending on|either one|versus|replikat|4k, complete|wachsverdichter",
                            re.I)
    excluded = {row["caption"] for row in generated if suspicious.search(row["caption"])}
    additions = [row for row in augmented if not any(caption in row["prompt"] for caption in excluded)]
    groups = {row["group_id"] for row in original}
    if any(row["group_id"] not in groups or row["split"] != "train" for row in additions):
        raise ValueError("Paraphrases must come exclusively from original training groups")
    blended = original + additions
    Random(9703).shuffle(blended)
    write_rows("wide-mixed-train.jsonl", blended)
    catalogs = json.loads((ARTIFACTS / "catalogs.json").read_text())
    trial = json.loads((ARTIFACTS / "etim-hour-20261202-09-wide-natural-development.json").read_text())
    natural = []
    for row in trial["results"]:
        expected = row["class_id"]
        options = row["menus"]["normalized"]
        prompt = class_prompt(catalogs[row["version"]], row["version"], row["evidence"], options, row["locale"])
        natural.append({**{key: row[key] for key in ("id", "group_id", "version", "locale")},
                        "class_id": expected, "source": "Natural development synthetic",
                        "prompt": prompt, "answer": CHOICES[options.index(expected)] if expected in options else UNKNOWN,
                        "options": options, "kind": "class", "target": expected})
    write_rows("wide-natural-development.jsonl", natural)
    summary = {"train_sha256": checksum("wide-mixed-train"),
               "natural_sha256": checksum("wide-natural-development"),
               "base_cases": len(original), "augmented_cases": len(additions),
               "excluded_captions": len(excluded), "mix": Counter(row["kind"] for row in blended)}
    (ARTIFACTS / "wide-mixed-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
