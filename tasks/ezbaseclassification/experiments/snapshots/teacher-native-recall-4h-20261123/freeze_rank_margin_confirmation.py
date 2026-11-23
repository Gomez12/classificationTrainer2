"""Separate the unscored supplier families before the prospective margin test."""

import json

from breadth_retrieval import normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from teacher import FOLDER, SESSION

origin = read_json(FOLDER / f"{SESSION}-11-qualify-new-native.json")
used = read_json(FOLDER / f"{SESSION}-13-fresh-fused-eight.json")["diagnostics"]
trace = ROOT / used["path"]
if digest(trace) != used["sha256"]:
    raise ValueError("The earlier native comparison changed")
with trace.open(encoding="utf-8") as stream:
    previous = {json.loads(line)["base"]["group"] for line in stream}
rows = [row for row in normalized_rows(origin["evidence"]) if row["group"] not in previous]
keep = {row["id"] for row in rows}
menus = [row for row in normalized_rows(origin["menus"]) if row["id"] in keep]
if len(keep) != len(rows) or keep != {row["id"] for row in menus} or len(rows) + len(previous) != origin["qualified_groups"]:
    raise ValueError("The prospective margin cohort does not match the original family inventory")
write_json(FOLDER / "rank-margin-confirmation.json", {
    "evidence": persist(FOLDER / "rank-margin-unscored-evidence.jsonl.gz", rows),
    "menus": persist(FOLDER / "rank-margin-unscored-menus.jsonl.gz", menus),
    "excluded": used, "excluded_families": len(previous), "prospective_families": len(rows),
})
