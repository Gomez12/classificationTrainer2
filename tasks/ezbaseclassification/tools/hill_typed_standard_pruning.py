"""Measure omission of explicitly incompatible catalog standards from candidate menus."""

import argparse
from collections import Counter
from pathlib import Path
import sys
from time import monotonic

from breadth_retrieval import normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_model import assert_inputs
from hill_typed_standard_options import CAPTION_STANDARD, typed_codes
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.catalog_evidence import literal
from teacher import FOLDER, RELEASE, update_current


def standard_key(code):
    parts = code.split()
    return parts[-2], parts[-1]


def conflicting_options(evidence, menu, catalog, locale):
    codes = {standard_key(code) for code in typed_codes(evidence)}
    if not codes:
        return (), ()
    fields = {literal(chunk.partition(": ")[0]) for chunk in evidence.split(" | ") if ": " in chunk}
    if not fields.intersection({"material", "finish", "construction"}):
        return (), ()
    option_codes = {path: {standard_key(literal(match[0]))
                           for match in CAPTION_STANDARD.finditer(catalog.labels(path, locale)[-1] or "")}
                    for path in menu}
    matching = [path for path in menu if codes & option_codes[path]]
    if not matching or len({path.rpartition("/")[0] for path in matching}) != 1:
        return (), ()
    systems = {system for system, _ in codes}
    conflicts = [path for path in menu if path not in matching
                 and any(system in systems for system, _ in option_codes[path])]
    return matching, conflicts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog

    catalog = Catalog(ROOT / config["current_catalog"])
    cases, changes, counts = [], [], Counter()
    for case in normalized_rows(config["panel"]):
        stored = case[config["menu_field"]]
        matching, blocked = conflicting_options(case["evidence"], stored, catalog, case["language"])
        candidate = [path for path in stored if path not in blocked]
        if not candidate or set(candidate) - catalog.nodes.keys() or set(matching) - set(candidate):
            raise ValueError("A standard-filtered menu lost its corroborated candidates")
        counts["records"] += 1
        counts["changed menus"] += bool(blocked)
        counts["reference exact offered"] += case["expected"] in stored
        counts["candidate exact offered"] += case["expected"] in candidate
        if blocked:
            changes.append({"id": case["id"], "matching": matching, "removed": blocked,
                            "expected_was_removed": case["expected"] in blocked})
        cases.append({**case, "menu": stored, "candidate_menu": candidate})
    path = FOLDER / f"{config['id']}.json"
    panel = persist(FOLDER / f"{config['id']}-pruned-standard-options.jsonl.gz", cases)
    report = {"catalog": catalog.version, "panel": panel, "counts": counts, "changes": changes,
              "training_eligible": False, "seconds": monotonic() - started}
    write_json(path, report)
    update_current(phase=f"Checked explicit standard conflicts on {len(cases)} frozen menus",
                   hill_metrics=dict(counts), provenance={"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)},
                   device="cpu")


if __name__ == "__main__":
    main()
