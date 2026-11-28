"""Offer current type options from narrow physical cues in verified BMEcat product text."""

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


REDUCER = "plastic cable entry reduction"
JUNCTION = "complete cable junction box"
PLUG = "closed polyethylene cable entry plug"
EMPTY = "compact empty ABS electrical enclosure"
OPTIONS = {("de", REDUCER): ["20323/272813/272820/272835"],
           ("de", JUNCTION): ["20323/20484/20485/20486"],
           ("de", PLUG): ["20323/272813/272816/272830"],
           ("de", EMPTY): ["20323/273695/273696/273702"]}


def product_type(evidence):
    fields = {}
    for chunk in evidence.split(" | "):
        key, separator, value = chunk.partition(": ")
        if not separator or key in fields:
            return None
        fields[key] = literal(value)
    title, body, brand = (fields.get(key, "") for key in ("Name", "Description", "Brand"))
    if brand == "agro":
        match = re.fullmatch(r"reduktionsflansch kunststoff pg\s*(\d+)\s*-\s*pg\s*(\d+)", title)
        if match and int(match[1]) > int(match[2]) and body.startswith("reduktionen kunststoff"):
            return REDUCER
    elif brand == "spelsberg":
        if (title.startswith("wke ") and title.endswith(" kabelabzweigkasten") and
                body.startswith("kabelabzweigkasten,") and all(text in body for text in ("reihenklemmen", "befestigungsstellen"))):
            return JUNCTION
        if (title.startswith("verschlussstopfen vst m") and
                all(text in body for text in ("geschlossener dichtungsmembran", "polyethylen"))):
            return PLUG
        if (title.startswith("leergehäuse tg abs ") and body.startswith("leergehäuse tg abs ") and
                "kasten und deckel: abs" in body):
            return EMPTY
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
    if any(path not in catalog.leaves for paths in OPTIONS.values() for path in paths):
        raise ValueError("The verified type option is not a current leaf")
    records, changes, counts = [], [], Counter()
    for row in normalized_rows(config["panel"]):
        evidence, original = row["challenger_evidence"], row["candidate_menu"]
        kind = product_type(evidence) if row["language"] == "de" else None
        proposed, added = revised_menu(original, (kind,), OPTIONS, "de") if kind else (original, ())
        expected = row["expected"]
        counts["reference exact options"] += bool(expected and expected in original)
        counts["qualified exact options"] += bool(expected and expected in proposed)
        counts["review control menu changes"] += bool(not expected and added)
        if added:
            changes.append({"product_id": row["product_id"], "verified_type": kind, "added": added})
        records.append({**row, "evidence": evidence, "menu": original, "candidate_menu": proposed})
    target = FOLDER / f"{config['id']}.json"
    panel = persist(target.with_suffix(".jsonl.gz"), records)
    write_json(target, {"panel": panel, "counts": counts, "changes": changes,
                        "catalog": catalog.version, "seconds": monotonic() - started})
    update_current(phase="Checked four source-qualified aliases against the current catalog choices",
                   hill_metrics=dict(counts), device="cpu",
                   provenance={"path": target.relative_to(ROOT).as_posix(), "sha256": digest(target)})


if __name__ == "__main__":
    main()
