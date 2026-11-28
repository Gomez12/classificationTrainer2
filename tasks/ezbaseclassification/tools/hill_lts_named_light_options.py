"""Offer explicitly described LED-strip products using verified native source terminology."""

import argparse
from collections import Counter
from pathlib import Path
import sys
from time import monotonic

from breadth_retrieval import normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_model import assert_inputs
from hill_typed_standard_options import revised_menu
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.catalog_evidence import literal
from teacher import FOLDER, RELEASE, update_current


STRIP = "flexible LED strip on a roll"
CONNECTOR = "DecoLine LED strip connection terminal"
OPTIONS = {("de", STRIP): ["20323/20669/64855/65777"],
           ("de", CONNECTOR): ["20323/20669/64856/64881"]}


def cue(evidence):
    chunks = evidence.split(" | ")
    labels = {literal(value) for field in chunks if (value := field.removeprefix("Name: ")) != field}
    if len(labels) != 1:
        return None
    name, = labels
    evidence = literal(evidence)
    if "led-lichtband" in name and all(text in evidence for text in ("auf rolle", "kürzbar")):
        return STRIP
    if (name == "decoline anschlussklemme (1 stück)"
            and all(text in evidence for text in ("brand: lts licht & leuchten gmbh", "schneidklemmtechnik",
                                                  "anschluss von zwei leitungen"))):
        return CONNECTOR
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
    leaves = set(catalog.leaves)
    if any(set(paths) - leaves for paths in OPTIONS.values()):
        raise ValueError("One of the verified LED article options is not current")
    counts, cases, changes = Counter(), [], []
    for row in normalized_rows(config["panel"]):
        evidence, original = row["challenger_evidence"], row["candidate_menu"]
        kind = cue(evidence) if row["language"] == "de" else None
        revised, inserted = revised_menu(original, (kind,), OPTIONS, row["language"]) if kind else (original, ())
        counts["records"] += 1
        counts["reference exact option"] += bool(row["expected"] and row["expected"] in original)
        counts["new exact option"] += bool(row["expected"] and row["expected"] in revised)
        counts["review controls affected"] += bool(not row["expected"] and inserted)
        if inserted:
            changes.append({"product_id": row["product_id"], "cue": kind, "added": inserted})
        cases.append({**row, "evidence": evidence, "menu": original, "candidate_menu": revised})
    panel = persist(FOLDER / f"{config['id']}.jsonl.gz", cases)
    report = FOLDER / f"{config['id']}.json"
    write_json(report, {"catalog": catalog.version, "panel": panel, "counts": counts, "changes": changes,
                        "seconds": monotonic() - started})
    update_current(phase="Verified qualified LED strip terminology against current options",
                   hill_metrics=dict(counts), provenance={"path": report.relative_to(ROOT).as_posix(),
                                                        "sha256": digest(report)}, device="cpu")


if __name__ == "__main__":
    main()
