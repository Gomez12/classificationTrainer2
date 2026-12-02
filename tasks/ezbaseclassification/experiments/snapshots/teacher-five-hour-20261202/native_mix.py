"""Prepare a mixed curriculum with manually supported original supplier examples."""
from collections import Counter, deque
from pathlib import Path
from random import Random
from time import perf_counter

from framework.methodology.state import ROOT, digest, read_json, write_json
from runtime.retrieval import ProductSearch
from teacher_wide_breadth_dataset import make_menu
from teacher_wide_numeric import Catalog

started = perf_counter()
task = Path.cwd()
session = task / "assets/sessions/teacher-five-hour-20261202"
output = session / "11-native-weighted-curriculum"
review = read_json(output / "review.json")
queue = session / "10-native-training-sample/review-queue.json"
if digest(queue) != review["queue_sha256"]:
    raise ValueError("The reading list differs from the human-reviewed source evidence")
source = session / "07-large-training/training.json"
first = read_json(source)
baseline = read_json(session / "07-large-training/prepare-config.json")
guard = read_json(task / "datasets/checkdata/million-training-exclusions-v1.manifest.json")
blocked = set(guard["family_ids"]) | set(baseline["held_out_families"])
blocked_leaves = set(guard["blocked_leaves"])
catalog = Catalog(ROOT / baseline["catalog"])
lexical = ProductSearch(catalog)
allowed = {leaf for leaf in catalog.leaves if leaf not in blocked_leaves and leaf.rsplit("/", 1)[0] not in blocked}
reserves = sorted(allowed)
approved = {item["id"] for item in review["approved"]}
original = [row for row in read_json(queue) if row["id"] in approved]
native = []
for index, row in enumerate(original):
    if index % 10 == 7:
        ordinal = 7
    else:
        ordinal = (0, 1, 2, 0, 1, 2, 0, 1, 0, 1)[index % 10]
    if row["source_leaf"] not in allowed:
        raise ValueError("A reviewed supplier group overlaps a protected family")
    prepared = make_menu(lexical, catalog, {**row, "origin": "supplier"}, allowed, reserves, ordinal, 20261202511)
    native.append(prepared)
    if (index + 1) % 20 == 0:
        print(f"Prepared {index + 1} original cases", flush=True)
existing_native = [row for row in first if row["origin"] == "supplier" and row["source_leaf"] in allowed]
synthetic = [row for row in first if row["origin"] == "synthetic" and row["source_leaf"] in allowed]
rng = Random(20261202511)
rng.shuffle(existing_native)
rng.shuffle(synthetic)
originals = deque(native + existing_native)
manufactured = deque(synthetic)
mixed, family_ids = [], set()
while originals or manufactured:
    for _ in range(2):
        if originals:
            row = originals.popleft()
            if row["family"] not in family_ids:
                mixed.append(row)
                family_ids.add(row["family"])
    for _ in range(2):
        if manufactured:
            row = manufactured.popleft()
            if row["family"] not in family_ids:
                mixed.append(row)
                family_ids.add(row["family"])
for row in mixed:
    if len(row["paths"]) != 200 or len(set(row["paths"])) != 200 or not set(row["paths"]) <= allowed:
        raise ValueError(f"Malformed or protected option in training group {row['id']}")
    if row["target"] and row["paths"][row["target"] - 1] != row["source_leaf"]:
        raise ValueError("Target identity changed during curriculum preparation")
file = output / "training.json"
write_json(file, mixed)
write_json(output / "manifest.json", {
    "records": len(mixed), "families": len(family_ids), "new_native_families": len(native),
    "origins": Counter(row["origin"] for row in mixed), "width": 200,
    "languages": Counter(row["language"] for row in mixed),
    "native_formats": Counter(row["format"] for row in mixed if row["origin"] == "supplier"),
    "native_languages": Counter(row["language"] for row in mixed if row["origin"] == "supplier"),
    "review_controls": sum(not row["target"] for row in mixed),
    "sha256": digest(file), "review_sha256": digest(output / "review.json"),
    "previous_training_sha256": digest(source), "seconds": perf_counter() - started,
})
