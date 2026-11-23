"""Freeze supplier evidence and menus with the development families removed."""

import json

from breadth_retrieval import normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from teacher import FOLDER, TASK

prior = read_json(TASK / "experiments/configs/teacher-hill-20261123-20-dirtyinput-comparison.json")
receipt = read_json(ROOT / ".artifacts/ezbaseclassification/teacher-hill-20261123/teacher-hill-20261123-20-dirtyinput-comparison.json")
trace = ROOT / receipt["diagnostics"]["path"]
if digest(trace) != receipt["diagnostics"]["sha256"]:
    raise ValueError("The development split trace changed")
with trace.open(encoding="utf-8") as handle:
    tested = {json.loads(line)["fitted"]["id"] for line in handle}


def families(row):
    labels = [row["expected"], *row.get("possible_leaves", [])]
    return {row["group"], *(label.rpartition("/")[0] for label in labels if label)}


source = list(normalized_rows(prior["panel"]))
reserved = set().union(*(families(row) for row in source if row["id"] in tested))
selected = [row for row in source if families(row).isdisjoint(reserved)]
ids = {row["id"] for row in selected}
if ids & tested or len({row["group"] for row in selected}) < 200:
    raise ValueError("Insufficient independent native confirmation families")
menus = [row for row in normalized_rows(prior["menus"]) if row["id"] in ids]
if {row["id"] for row in menus} != ids:
    raise ValueError("The confirmation evidence and candidate menus differ")
write_json(FOLDER / "native-confirmation-freeze.json", {
    "panel": persist(FOLDER / "native-confirmation-evidence.jsonl.gz", selected),
    "menus": persist(FOLDER / "native-confirmation-menus.jsonl.gz", menus),
    "development_trace": receipt["diagnostics"], "excluded_families": len(reserved),
    "available_families": len({row["group"] for row in selected}),
    "eligible": sum(bool(row["expected"]) for row in selected),
    "review_controls": sum(not row["expected"] for row in selected),
    "source": prior["panel"], "source_menus": prior["menus"],
})
