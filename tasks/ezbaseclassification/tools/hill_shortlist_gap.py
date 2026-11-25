"""Distinguish missing families and missing local variants on frozen candidate lists."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import re
import sys
from time import monotonic

from breadth_retrieval import normalized_rows
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_model import assert_inputs
from hill_rank_margin import load_arm
from teacher import CATALOG, FOLDER, RELEASE, update_current


STANDARD = re.compile(r"\b(DIN(?:\s+EN)?|ISO|EN(?:\s+ISO)?)\s*(\d{3,6})\b", re.IGNORECASE)


def standards(text):
    return {(" ".join(kind.upper().split()), number) for kind, number in STANDARD.findall(text)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    started = monotonic()
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog

    catalog = Catalog(CATALOG)
    scope = {row["id"]: row for row in normalized_rows(config["panel"])}
    scored = [row for trace in config["traces"] for row in load_arm(trace)]
    if len(scored) != len(scope) or {row["id"] for row in scored} != scope.keys():
        raise ValueError("The shortlisted records do not match the registered supplier scope")
    groups = defaultdict(Counter)
    examples = defaultdict(list)
    for item in scored:
        row = scope[item["id"]]
        target = row["expected"]
        if not target or target != item["expected"] or row["group"] != item["group"]:
            raise ValueError("Unexpected reference identity in the supplier trace")
        expected_family = target.rpartition("/")[0]
        if target in item["menu"]:
            category = "exact_offered"
        elif any(leaf.rpartition("/")[0] == expected_family for leaf in item["menu"]):
            category = "family_offered_exact_missing"
        else:
            category = "family_missing"
        cues = standards(row["evidence"])
        signatures = [standards(label) for label in catalog.nodes[target].values()]
        shared = cues.intersection(*signatures)
        any_shared = cues.intersection(set().union(*signatures))
        for name in ("all", f"reference_grade::{row.get('reference_grade','unknown')}", f"format::{row['format']}"):
            group = groups[name]
            group.update((category, "records"))
            group["with_standard"] += bool(cues)
            group["standard_matches_all_catalog_translations"] += bool(shared)
            if category != "exact_offered" and cues:
                group["standard_in_missing_case"] += 1
                group["matching_standard_in_missing_case"] += bool(shared)
                group["standard_matches_any_translation_in_missing_case"] += bool(any_shared)
        if category != "exact_offered" and len(examples[category]) < 6:
            examples[category].append({"id": row["id"], "expected": target, "menu": item["menu"],
                                       "standard_codes": sorted(cues), "shared_codes": sorted(shared)})
    output = FOLDER / f"{config['id']}.json"
    write_json(output, {"groups": groups, "examples": examples, "seconds": monotonic() - started})
    update_current(phase="Separated missing catalog families, missing local variants and technical codes",
                   hill_metrics=dict(groups["all"]),
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)},
                   device="cpu")


if __name__ == "__main__":
    main()
