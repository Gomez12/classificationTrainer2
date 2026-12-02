"""Build a private Teacher reading list from supplier groups and catalog paths."""
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

from framework.methodology.state import digest, read_json, write_json

started = perf_counter()
assets = Path("assets/sessions")
session = assets / "teacher-five-hour-20261202"
directory = session / "10-native-training-sample"
previous = assets / "teacher-breadth-first-2h-20261202"
table = next(previous.glob("*01-expand-native-source-sample.json"))
catalog = Path("references/catalogs/ezbase-2c326a7942e50dfe69df.json.gz")
with gzip.open(catalog, "rt") as stream:
    nodes = json.load(stream)["nodes"]
seen = set(read_json(session / "07-large-training/prepare-config.json")["held_out_families"])
guard = read_json(Path("datasets/checkdata/million-training-exclusions-v1.manifest.json"))
seen.update(guard["family_ids"])
seen.update(row["family"] for row in read_json(session / "07-large-training/training.json"))
for file in sorted(previous.glob("*held-out-only.json")) + sorted(previous.glob("*64-freeze-source-role-stress-original_order.json")):
    for row in read_json(file):
        if isinstance(row, dict) and (key := row.get("expected") or row.get("source_leaf")):
            seen.add(key.rsplit("/", 1)[0])

groups = defaultdict(list)
for row in read_json(table)["candidates"]:
    path = row["source_leaf"]
    if path not in nodes or path in guard["blocked_leaves"] or row["family"] in seen:
        continue
    groups[row["family"]].append(row)

selected, footprint = [], Counter()
for family in sorted(groups, key=lambda group: (
    not any(row["language"] == "de" for row in groups[group]),
    sha256(f"native-10|{group}".encode()).hexdigest(),
)):
    row = min(groups[family], key=lambda candidate: (footprint[candidate["source"]] * 5
              + footprint[candidate["language"]] + footprint[candidate["format"]],
              candidate["proof"] == "exact supplier field",
              -min(len(candidate["evidence"]), 700), candidate["id"]))
    for key in ("source", "language", "format"):
        footprint[row[key]] += 1
    items = row["source_leaf"].split("/")
    label = [nodes["/".join(items[:i])][row["language"]] for i in range(1, 5)]
    selected.append({**row, "official_hierarchy": label})
write_json(directory / "review-queue.json", selected)
write_json(directory / "result.json", {
    "eligible_reading_groups": len(selected), "catalog": digest(catalog), "source": digest(table),
    "languages": Counter(row["language"] for row in selected), "formats": Counter(row["format"] for row in selected),
    "source_count": len({row["source"] for row in selected}),
    "queue_sha256": digest(directory / "review-queue.json"), "seconds": perf_counter() - started,
})
