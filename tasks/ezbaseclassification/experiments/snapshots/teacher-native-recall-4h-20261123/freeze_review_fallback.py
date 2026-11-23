"""Freeze alternate menus for products sent to review by the measured rank policy."""

import json

from breadth_retrieval import normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_native_retrieval import merge_menu
from hill_rank_margin import choose
from teacher import FOLDER, SESSION

policy = read_json(FOLDER / f"{SESSION}-17-rank-margin-diagnostic.json")["policies"]["ranked"]
original = read_json(FOLDER / f"{SESSION}-03-fused-eight-weights-fixed.json")["diagnostics"]
trace = ROOT / original["path"]
if digest(trace) != original["sha256"]:
    raise ValueError("The primary model scores changed")
menu_data = read_json(FOLDER / f"{SESSION}-02-multiview-retrieval.json")["menus"]
details = {row["id"]: row["menus"] for row in normalized_rows(menu_data)}
alternatives = []
baseline = FOLDER / "review-fallback-baseline.jsonl"
with trace.open(encoding="utf-8") as source, baseline.open("x", encoding="utf-8") as output:
    for line in source:
        prior = choose(json.loads(line)["fitted"], policy)
        if prior["prediction"]:
            continue
        values = details[prior["id"]]
        initial = values["fused_eight"]
        if initial != prior["menu"]:
            raise ValueError("The primary menu does not match the ranked-score trace")
        extra = [leaf for leaf in (*values["fused_twelve"][8:], *values["reference_eight"]) if leaf not in initial]
        menu = merge_menu(initial[:4], extra, initial, width=8)
        if menu == initial:
            continue
        alternatives.append({"id": prior["id"], "menus": {"fallback": menu}})
        output.write(json.dumps(prior, ensure_ascii=False) + "\n")
write_json(FOLDER / "review-fallback.json", {
    "baseline": {"path": baseline.relative_to(ROOT).as_posix(), "sha256": digest(baseline)},
    "menus": persist(FOLDER / "review-fallback-menus.jsonl.gz", alternatives),
    "retained_primary_slots": 4, "family_cases": len(alternatives), "input_score_trace": original,
})
