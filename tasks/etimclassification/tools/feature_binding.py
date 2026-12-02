"""Add grounded counterexamples for neighboring features that share units or values."""

from collections import Counter
from hashlib import file_digest
import json
from random import Random

from runtime.decisions import compact, feature_options, label
from tools.prepare_cases import ARTIFACTS, feature_case, read_rows, write_rows


def main():
    rng = Random(381836)
    base = read_rows("wide-mixed-train.jsonl")
    rows = [row for row in base if row["kind"] == "feature" and row["target"] is not None]
    rng.shuffle(rows)
    catalogs = json.loads((ARTIFACTS / "catalogs.json").read_text())
    added = []
    counts = Counter()
    for row in rows:
        if counts[row["group_id"]] >= 2:
            continue
        cat = catalogs[row["version"]]
        cls = cat["Class"][row["class_id"]]
        original = cat["Feature"][row["feature_id"]]
        locale = row["locale"]
        evidence = row["prompt"].splitlines()[2].removeprefix("Product: ")
        stated = compact(label(original, locale))
        if not stated or stated not in compact(evidence):
            continue
        neighbors = sorted(cls["features"])
        rng.shuffle(neighbors)
        for feature_id in neighbors:
            entry = cat["Feature"][feature_id]
            name = compact(label(entry, locale))
            if feature_id == row["feature_id"] or not name or name in compact(evidence):
                continue
            if not set(name.split()).isdisjoint(stated.split()):
                continue
            options = feature_options(cat, cls["features"][feature_id], entry["type"], evidence, locale)
            if not options or entry["type"] == "Logical":
                continue
            new = {**row, "evidence": evidence, "source": "IXF feature-binding synthetic"}
            added.append(feature_case(new, cat, feature_id, None, options, rng))
            counts[row["group_id"]] += 1
            break
        if len(added) == 1500:
            break
    joined = [*base, *added]
    rng.shuffle(joined)
    target = "feature-binding-train.jsonl"
    write_rows(target, joined)
    with (ARTIFACTS / target).open("rb") as stream:
        checksum = file_digest(stream, "sha256").hexdigest()
    summary = {"added_unsupported_values": len(added), "groups": len(counts), "total_decisions": len(joined),
               "sha256": checksum}
    (ARTIFACTS / "feature-binding-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
