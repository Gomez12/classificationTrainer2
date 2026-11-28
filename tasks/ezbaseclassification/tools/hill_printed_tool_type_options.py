"""Compare exact catalogue option anchors for explicitly identified printed product types."""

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


SAFETY_PIN = re.compile(r"safety pins?(?:,|$)", re.IGNORECASE)
TERMINAL_CRIMPER = re.compile(r"crimping pliers for (?:un)?insulated electrical terminals\b", re.IGNORECASE)


def anchored_caption(evidence):
    names = [value for field in evidence.split(" | ") if (value := field.removeprefix("Name: ")) != field]
    if len(names) != 1:
        return None
    if SAFETY_PIN.match(names[0]) and "first-aid kit" in literal(evidence):
        return "Safety pin"
    if TERMINAL_CRIMPER.match(names[0]) and "vde" not in literal(evidence):
        return "Cable socket pliers"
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
    index = defaultdict(list)
    for path in catalog.leaves:
        name = catalog.labels(path, "en")[-1]
        if name:
            index[literal(name)].append(path)
    matched, changes, counts = [], [], Counter()
    for row in normalized_rows(config["panel"]):
        evidence, menu = row["challenger_evidence"], row["candidate_menu"]
        name = anchored_caption(evidence) if row["language"] == "en" else None
        by_caption = index[literal(name)] if name else ()
        after = menu
        if len(by_caption) == 1 and by_caption[0] not in menu:
            after = [by_caption[0], *menu][:8]
            changes.append({"id": row["id"], "anchor": name, "added": by_caption[0],
                            "removed": [path for path in menu if path not in after]})
        counts["compared records"] += 1
        counts["reference exact offered"] += row["expected"] in menu
        counts["candidate exact offered"] += row["expected"] in after
        matched.append({**row, "evidence": evidence, "menu": menu, "candidate_menu": after})
    output = FOLDER / f"{config['id']}.json"
    panel = persist(FOLDER / f"{config['id']}-source-type-anchors.jsonl.gz", matched)
    report = {"catalog": catalog.version, "panel": panel, "counts": counts, "changes": changes,
              "training_eligible": False, "seconds": monotonic() - started}
    write_json(output, report)
    update_current(phase=f"Checked {len(matched)} printed-source product menus for verified type anchors",
                   hill_metrics={**counts,"changed":len(changes)},
                   provenance={"path":output.relative_to(ROOT).as_posix(),"sha256":digest(output)},device="cpu")


if __name__ == "__main__":
    main()
