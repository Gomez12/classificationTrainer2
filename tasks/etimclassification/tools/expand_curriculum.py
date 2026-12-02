"""Cover additional independent training groups using only official ETIM catalogs."""

from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path
from random import Random

from runtime.decisions import ClassSearch, label
from tools.prepare_cases import (ARTIFACTS, balanced, classify_case, feature_case, read_rows,
                                 synthetic, write_rows)


def main():
    rng = Random(90412)
    catalogs = json.loads((ARTIFACTS / "catalogs.json").read_text())
    starting = read_rows("wide-mixed-train.jsonl")
    trained = {row["class_id"] for row in starting}
    reserved = {row["class_id"] for panel in ("development", "confirmation", "authored", "wide-natural-development")
                for row in read_rows(panel + ".jsonl")}
    pool = synthetic(catalogs, trained | reserved, rng)
    plans = {row["id"]: (code, value, opts) for row, code, value, opts in pool}
    rows = balanced((row for row, *_ in pool if row["split"] == "train"), 4000, 1, 90412)
    index = ClassSearch(catalogs, [])
    added = []
    for ordinal, row in enumerate(rows):
        catalog = catalogs[row["version"]]
        case = classify_case(row, catalogs, index, rng, train=True)
        if case:
            added.append(case)
        code, value, options = plans[row["id"]]
        added.append(feature_case(row, catalog, code, value, options.copy(), rng))
        if ordinal % 4 == 2:
            caption = label(catalog["Class"][row["class_id"]], row["locale"])
            negative = {**row, "evidence": f"{caption} | {row['locale'].upper()} product listing. See specifications."}
            added.append(feature_case(negative, catalog, code, None, options.copy(), rng))
    mixed = starting + added
    rng.shuffle(mixed)
    write_rows("catalog-expanded-train.jsonl", mixed)
    path = ARTIFACTS / "catalog-expanded-train.jsonl"
    with path.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    metric = {"new_groups": len({row["group_id"] for row in added}),
              "new_families": len({row["catalog_group"] for row in added} -
                                  {row["catalog_group"] for row in starting}),
              "new_decisions": len(added), "total": len(mixed), "sha256": digest,
              "release_counts": Counter(row["version"] for row in added)}
    (ARTIFACTS / "catalog-expanded-summary.json").write_text(json.dumps(metric, indent=2) + "\n")
    print(json.dumps(metric, indent=2))


if __name__ == "__main__":
    main()
