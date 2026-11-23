"""Reserve supplier cases from families unused in the earlier model comparisons."""

import json

from breadth_retrieval import normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from teacher import SESSION, TASK

previous = "teacher-expanded-fit-20261123-09-fresh-dirtyinput"
config = read_json(TASK / f"experiments/configs/{previous}.json")
earlier = ROOT / ".artifacts/ezbaseclassification/teacher-expanded-fit-20261123"
descriptor = read_json(earlier / f"{previous}.json")["diagnostics"]
trace = ROOT / descriptor["path"]
if digest(trace) != descriptor["sha256"]:
    raise ValueError("The earlier comparison trace did not verify")
with trace.open(encoding="utf-8") as stream:
    scored = {json.loads(line)["base"]["id"] for line in stream}


def families(row):
    leaves = [row["expected"], *row.get("possible_leaves", [])]
    return {row["group"], *(leaf.rpartition("/")[0] for leaf in leaves if leaf)}


source = list(normalized_rows(config["panel"]))
if not scored <= {row["id"] for row in source}:
    raise ValueError("Earlier case identities do not belong to the parent panel")
excluded = set().union(*(families(row) for row in source if row["id"] in scored))
reserved = [row for row in source if families(row).isdisjoint(excluded)]
ids = {row["id"] for row in reserved}
if ids & scored or len(ids) != len(reserved) or not ids:
    raise ValueError("Prospective identities overlap or repeat")
menus = [row for row in normalized_rows(config["menus"]) if row["id"] in ids]
if {row["id"] for row in menus} != ids:
    raise ValueError("The prospective shortlist does not match its reference panel")
destination = ROOT / ".artifacts/ezbaseclassification" / f"{SESSION}-preparation"
write_json(destination / "prospective-native.json", {
    "panel": persist(destination / "prospective-native-evidence.jsonl.gz", reserved),
    "menus": persist(destination / "prospective-native-menus.jsonl.gz", menus),
    "earlier_comparison": descriptor, "excluded_families": len(excluded),
    "families": len({row["group"] for row in reserved}),
    "eligible": sum(bool(row["expected"]) for row in reserved),
    "controls": sum(not row["expected"] for row in reserved),
    "sources": sorted({row["source"] for row in reserved}),
    "origin": config["panel"],
})
