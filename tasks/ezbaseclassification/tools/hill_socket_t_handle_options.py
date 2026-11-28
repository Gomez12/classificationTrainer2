"""Find the distinct current socket accessory for a printed T-handle and drive size."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import re
import sys
from time import monotonic

from breadth_retrieval import normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_model import assert_inputs
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.catalog_evidence import literal
from teacher import FOLDER, RELEASE, update_current


T_HANDLE = re.compile(r"t[- ]handle (\d/\d)\s*(?:inch|[\"”])", re.IGNORECASE)
T_SPANNER = re.compile(r"t[- ]spanner,? (\d/\d)\s*[\"”]", re.IGNORECASE)


def matching_size(row):
    if row["language"] != "en" or not row["parent_location"]:
        return None
    title = row["locations"][0]["description"]
    parent = literal(row["parent_location"]["title"])
    size = T_HANDLE.fullmatch(title)
    if size and "socket wrench assortment" in parent and re.search(rf"(?<!\d){re.escape(size[1])}\s*[\"”]", parent):
        return size[1]
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog

    catalog = Catalog(ROOT / config["current_catalog"])
    choices = defaultdict(set)
    for path in catalog.leaves:
        hierarchy = catalog.labels(path, "en")
        match = T_SPANNER.fullmatch(hierarchy[-1])
        if match and [literal(label) for label in hierarchy[1:3]] == ["socket spanner tools", "socket accessories"]:
            choices[match[1]].add(path)

    counts = Counter()
    records = []
    for row in normalized_rows(config["panel"]):
        reference = row["menu"]
        expected = row["expected"]
        evidence, menu = row["evidence"], reference
        options = choices[matching_size(row)]
        if len(options) == 1:
            option, = options
            if option not in menu:
                menu = [option, *menu][:8]
                evidence = row["challenger_evidence"]
                counts["inserted source-corroborated option"] += 1
        counts["reference exact available"] += bool(expected and expected in reference)
        counts["candidate exact available"] += bool(expected and expected in menu)
        records.append({**row, "challenger_evidence": evidence, "candidate_menu": menu})
    result = FOLDER / f"{config['id']}.json"
    panel = persist(result.with_suffix(".jsonl.gz"), records)
    write_json(result, {"panel": panel, "counts": counts, "catalog": catalog.version,
                        "training_eligible": False, "seconds": monotonic() - started})
    update_current(phase="Checked unique socket accessory option for printed T-handle",
                   hill_metrics=dict(counts), device="cpu",
                   provenance={"path": result.relative_to(ROOT).as_posix(), "sha256": digest(result)})


if __name__ == "__main__":
    main()
