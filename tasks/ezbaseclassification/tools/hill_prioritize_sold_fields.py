"""Place explicit sold-item fields ahead of device context while preserving every field."""

import argparse
from collections import Counter
from pathlib import Path
import re
import sys
from time import monotonic

from breadth_datasets import folding
from breadth_retrieval import normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from golden_input_scope import COMPATIBILITY
from hill_host_context_menus import HOST_FIELDS
from hill_model import assert_inputs
from hill_native_compatibility_profile import FIELD_QUALIFIER, PROSE
from hill_reference_roles import SUPPLY_FIELDS
from hill_selective_family_retry import matched_reference, write_trace
from teacher import FOLDER, RELEASE, update_current


SEPARATE = re.compile(r"\b(?:apart te bestellen|ordered separately|proposée séparément|separat lieferbar|"
                      r"excluded from this delivery|niet inbegrepen|non compris|nicht im lieferumfang)\b", re.I)


def prioritize(evidence, title_fields, normalized_name):
    parts = evidence.split(" | ")
    titles, supplied, qualifiers, context = [], [], [], []
    for index, part in enumerate(parts):
        name, separator, value = part.partition(": ")
        if not separator or not value:
            continue
        field = folding(name)
        if field in title_fields:
            titles.append((index, normalized_name(value)))
        elif field in SUPPLY_FIELDS:
            supplied.append((index, normalized_name(value)))
        elif field in FIELD_QUALIFIER:
            qualifiers.append(index)
        elif field in HOST_FIELDS or PROSE.search(value) or COMPATIBILITY.search(value) or SEPARATE.search(value):
            context.append(index)
    if not context or not (supplied or qualifiers) or len({value for _, value in titles}) != 1:
        return evidence
    if len({value for _, value in supplied}) > 1:
        return evidence
    first = context[0]
    positions = [index for index, _ in titles + supplied if index > first]
    positions.extend(index for index in qualifiers if index > first)
    if not positions:
        return evidence
    moved = set(positions)
    return " | ".join(parts[:first] + [parts[index] for index in positions] +
                      [part for index, part in enumerate(parts[first:], first) if index not in moved])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    sys.path.insert(0, str(RELEASE))
    from runtime.product_names import TITLE_FIELDS, normalized_name

    titles = {folding(name) for name in TITLE_FIELDS}
    report = {}
    for label, scope in config["cohorts"].items():
        ordered = matched_reference(scope["panel"], scope["traces"])
        reference = {row["id"]: row for row in ordered}
        modified, paired, examples = [], [], []
        cases = Counter()
        for row in normalized_rows(scope["panel"]):
            if row["id"] not in reference:
                continue
            prior = row["evidence"]
            evidence = prioritize(prior, titles, normalized_name)
            if evidence == prior:
                continue
            if Counter(evidence.split(" | ")) != Counter(prior.split(" | ")):
                raise ValueError("Reordering removed or added a supplier field")
            modified.append({**row, "evidence": evidence})
            paired.append({"reference": reference[row["id"]]})
            cases[row.get("scope_evidence", row["format"])] += 1
            if len(examples) < 6:
                examples.append({"id": row["id"], "old": prior, "new": evidence})
        prefix = f"{config['id']}-{label}"
        report[label] = {"records": len(reference), "changed": len(modified), "kinds": cases, "examples": examples,
                         "panel": persist(FOLDER / f"{prefix}-evidence.jsonl.gz", modified),
                         "baseline": write_trace(f"{prefix}-selected-reference", paired)}
    output = FOLDER / f"{config['id']}.json"
    write_json(output, {"cohorts": report, "seconds": monotonic() - started})
    update_current(phase="Validated unchanged content in paired sold-item field order inputs",
                   hill_metrics={name: data["changed"] for name, data in report.items()},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
