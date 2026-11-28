"""Veto literal standard option insertions when typed supply fields conflict."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from time import monotonic

from breadth_retrieval import normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_model import assert_inputs
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.catalog_evidence import literal
from teacher import FOLDER, update_current


AXES = {
    "material": {"material", "materiaal", "matière", "werkstoff"},
    "surface": {"finish", "coating", "oberfläche", "afwerking", "finition"},
}
FIELDS = {name: axis for axis, names in AXES.items() for name in names}


def contradictory_axes(evidence):
    values = defaultdict(set)
    for field in evidence.split(" | "):
        key, separator, value = field.partition(": ")
        if separator and literal(value) and (axis := FIELDS.get(literal(key))):
            values[axis].add(literal(value))
    return sorted(axis for axis, contents in values.items() if len(contents) > 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    comparisons = {}
    for name, ref in config["panels"].items():
        counts = Counter()
        rows = []
        for product in normalized_rows(ref):
            veto = contradictory_axes(product["evidence"])
            incumbent, proposed = product["menu"], product["candidate_menu"]
            retained = incumbent if veto else proposed
            counts.update({"records": 1, "vetoed_signals": bool(veto and product["qualified_options"]),
                           "positive_signal_vetoes": bool(product["expected"] and veto and product["qualified_options"]),
                           "retained_changes": incumbent != retained,
                           "gain_in_exact_options": product["expected"] in retained and product["expected"] not in incumbent,
                           "lost_exact_options": product["expected"] in incumbent and product["expected"] not in retained})
            rows.append({**product, "candidate_menu": retained, "contradictory_axes": veto})
        comparisons[name] = {"metrics": counts, "panel": persist(FOLDER / f"{config['id']}-{name}.jsonl.gz", rows)}
    path = FOLDER / f"{config['id']}.json"
    write_json(path, {"comparisons": comparisons, "seconds": monotonic() - started, "new_model_forwards": 0})
    update_current(phase="Checked language-aware conflicts in separately supplied material and surface values",
                   hill_metrics={key: item["metrics"]["vetoed_signals"] for key, item in comparisons.items()},
                   provenance={"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)}, device="cpu")


if __name__ == "__main__":
    main()
