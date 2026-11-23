"""Freeze rank-policy reference predictions for the harder unknown-language cohort."""

import json

from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_rank_margin import choose, load_arm
from teacher import FOLDER, SESSION

comparison = read_json(FOLDER / f"{SESSION}-03-fused-eight-weights-fixed.json")
policy = read_json(FOLDER / f"{SESSION}-17-rank-margin-diagnostic.json")["policies"]["ranked"]
rows = load_arm({**comparison["diagnostics"], "arm": "fitted", "records": comparison["pairs"]})
selected = [choose(row, policy) for row in rows if row["language"] == "und"]
target = FOLDER / "hard-unknown-ranked-reference.jsonl"
with target.open("x", encoding="utf-8") as stream:
    for row in selected:
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
write_json(FOLDER / "hard-unknown-ranked-reference.json", {
    "path": target.relative_to(ROOT).as_posix(), "sha256": digest(target), "records": len(selected),
})
