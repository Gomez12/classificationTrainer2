"""Locate remaining family and leaf gaps in the frozen wide supplier candidate sets."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys
from time import monotonic

from breadth_retrieval import normalized_rows
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_fresh_native import caption_anchor
from hill_model import assert_inputs
from golden_input_scope import CaptionIndex
from teacher import FOLDER, RELEASE, update_current


def parent(path):
    return path.rsplit("/", 1)[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog
    from runtime.role_retrieval import product_fields

    catalog = Catalog(ROOT / config["current_catalog"])
    caption_index = CaptionIndex(catalog)
    result = {}
    total = 0
    for key, cohort in config["cohorts"].items():
        menus = {row["id"]: row["menus"] for row in normalized_rows(cohort["menus"])}
        breakdown = defaultdict(lambda: defaultdict(Counter))
        examples = defaultdict(list)
        classes = defaultdict(set)
        for item in normalized_rows(cohort["panel"]):
            identity = item["id"]
            expected = item["expected"]
            choices = menus.pop(identity)
            if not expected:
                continue
            family = parent(expected)
            anchor = caption_anchor(caption_index, item["evidence"])
            grade = "corroborated" if anchor and anchor[0] == expected else "conflicting" if anchor else "unresolved"
            title, details, traits = product_fields(item["evidence"])
            strata = ("all", f"grade::{grade}", f"language::{item['language']}", f"source::{item['source']}")
            for name in config["policies"]:
                options = choices[name]
                in_family = any(parent(leaf) == family for leaf in options)
                status = "exact" if expected in options else "same family only" if in_family else "family absent"
                for stratum in strata:
                    breakdown[stratum][name].update(["items", status])
                if status != "exact":
                    classes[name, status].add(expected)
                label = f"{name}::{status}"
                if status != "exact" and len(examples[label]) < 10:
                    examples[label].append({"id": identity, "expected": expected, "grade": grade,
                                           "caption": catalog.nodes[expected]["nl-NL"], "title": title,
                                           "details": details[:200], "structured_traits": traits[:90]})
            total += 1
        if menus:
            raise ValueError("Some menu records did not retain their source")
        result[key] = {"breakdown": breakdown, "examples": examples,
                       "distinct_missing_by_cause": {f"{name}::{status}": len(paths)
                                                     for (name, status), paths in classes.items()}}
    receipt = FOLDER / f"{config['id']}.json"
    report = {"cohorts": result, "cases": total, "seconds": monotonic() - started}
    write_json(receipt, report)
    update_current(phase=f"Separated variant and family omissions for {total:,} supplier products",
                   hill_metrics={name: row["breakdown"]["all"] for name, row in result.items()},
                   provenance={"path": receipt.relative_to(ROOT).as_posix(), "sha256": digest(receipt)}, device="cpu")


if __name__ == "__main__":
    main()
