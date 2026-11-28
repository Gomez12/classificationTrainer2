"""Offer current housing classes using unambiguous ABB source cues."""

import argparse
from collections import Counter
from pathlib import Path
import re
import sys
from time import monotonic

from breadth_retrieval import normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_model import assert_inputs
from hill_typed_standard_options import revised_menu
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.catalog_evidence import literal
from teacher import FOLDER, RELEASE, update_current


COMPACT = "ARIA 32 compact polyester enclosure"
FLOOR = "TwinLine floor-standing powder-coated sheet-steel enclosure"
PATHS = {("de", COMPACT): ["20323/273695/273696/273702"],
         ("de", FLOOR): ["20323/273695/273697/273707"]}


def supplied_class(evidence):
    fields = {}
    for text in evidence.split(" | "):
        field, _, value = text.partition(": ")
        if field in fields:
            return None
        fields[field] = literal(value)
    name = fields.get("Name", "")
    description = fields.get("Description", "")
    if not fields.get("Brand", "").startswith("abb ag"):
        return None
    if (re.match(r"schrank 315\s*x\s*215\s*x\s*170 aria\b", name)
            and "glasfaser-verstärktem polyester hergestellt" in description):
        return COMPACT
    if (re.match(r"twinline n \d+ standschrank\b", name) and description.startswith("standschrank,") and
            all(value in description for value in ("leerschrank", "pulverbeschichtet", "gehäuse aus stahlblech"))):
        return FLOOR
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
    if any(set(paths) - set(catalog.leaves) for paths in PATHS.values()):
        raise ValueError("A qualified enclosure option is missing from the pinned catalog")
    counts, changes, cases = Counter(), [], []
    for row in normalized_rows(config["panel"]):
        evidence, menu = row["challenger_evidence"], row["candidate_menu"]
        anchor = supplied_class(evidence) if row["language"] == "de" else None
        revised, inserted = revised_menu(menu, (anchor,), PATHS, "de") if anchor else (menu, ())
        counts["reference exact option available"] += bool(row["expected"] and row["expected"] in menu)
        counts["qualified exact option available"] += bool(row["expected"] and row["expected"] in revised)
        counts["review control options changed"] += bool(not row["expected"] and inserted)
        if inserted:
            changes.append({"product_id": row["product_id"], "anchor": anchor, "added": inserted})
        cases.append({**row, "evidence": evidence, "menu": menu, "candidate_menu": revised})
    path = FOLDER / f"{config['id']}.json"
    panel = persist(path.with_suffix(".jsonl.gz"), cases)
    write_json(path, {"panel": panel, "catalog": catalog.version, "counts": counts, "changes": changes,
                      "training_eligible": False, "seconds": monotonic() - started})
    update_current(phase="Checked source-confirmed ABB housing options",
                   hill_metrics=dict(counts), provenance={"path": path.relative_to(ROOT).as_posix(),
                                                        "sha256": digest(path)}, device="cpu")


if __name__ == "__main__":
    main()
