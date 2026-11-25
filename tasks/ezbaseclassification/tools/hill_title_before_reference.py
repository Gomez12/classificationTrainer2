"""Move a unique product title ahead of explicit reference prose without dropping fields."""

import argparse
from collections import Counter
from pathlib import Path
import sys
from time import monotonic

from breadth_datasets import folding
from breadth_retrieval import normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_model import assert_inputs
from hill_reference_roles import DESCRIPTION_FIELDS, SENTENCE_BOUNDARY, is_reference_only
from hill_selective_family_retry import matched_reference, write_trace
from teacher import FOLDER, RELEASE, update_current


def title_before_reference(evidence, title_fields, normalize_name):
    parts = evidence.split(" | ")
    titles, references = [], []
    for index, part in enumerate(parts):
        key, separator, value = part.partition(": ")
        if not separator or not value:
            continue
        field = folding(key)
        if field in title_fields and not is_reference_only(value):
            titles.append((index, normalize_name(value)))
        elif field in DESCRIPTION_FIELDS and any(is_reference_only(sentence) for sentence in SENTENCE_BOUNDARY.split(value)):
            references.append(index)
    if not titles or not references or len({title for _, title in titles}) != 1:
        return evidence
    title, _ = titles[0]
    first_reference = references[0]
    if title < first_reference:
        return evidence
    return " | ".join(parts[:first_reference] + [parts[title]] + parts[first_reference:title] + parts[title + 1:])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    sys.path.insert(0, str(RELEASE))
    from runtime.product_names import TITLE_FIELDS, normalized_name

    title_fields = {folding(name) for name in TITLE_FIELDS}
    results = {}
    for label, cohort in config["cohorts"].items():
        full = matched_reference(cohort["panel"], cohort["traces"])
        baseline = {item["id"]: item for item in full}
        changed, reference, examples = [], [], []
        counts = Counter()
        for row in normalized_rows(cohort["panel"]):
            original = row["evidence"]
            evidence = title_before_reference(original, title_fields, normalized_name)
            if Counter(evidence.split(" | ")) != Counter(original.split(" | ")):
                raise ValueError("A title order trial lost or added product fields")
            if evidence == original:
                continue
            counts[row["format"]] += 1
            changed.append({**row, "evidence": evidence})
            reference.append({"reference": baseline[row["id"]]})
            if len(examples) < 6:
                examples.append({"id": row["id"], "original": original, "reordered": evidence})
        prefix = f"{config['id']}-{label}"
        results[label] = {"records": len(baseline), "changed": len(changed), "formats": counts, "examples": examples,
                          "panel": persist(FOLDER / f"{prefix}-evidence.jsonl.gz", changed),
                          "baseline": write_trace(f"{prefix}-selected-reference", reference)}
    output = FOLDER / f"{config['id']}.json"
    write_json(output, {"cohorts": results, "seconds": monotonic() - started})
    update_current(phase="Prepared title-order pairs with identical evidence fields",
                   hill_metrics={name: result["changed"] for name, result in results.items()},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
