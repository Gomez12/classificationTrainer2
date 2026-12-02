"""Build a breadth shard with fewer withheld positive catalog-caption examples."""

import argparse
from collections import Counter
from pathlib import Path
from random import Random

from framework.methodology.state import ROOT, digest, read_json, write_json
from teacher_wide_numeric import WIDTH


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = read_json(parser.parse_args().config)
    for path, checksum in config["inputs"].items():
        if digest(ROOT / path) != checksum:
            raise ValueError(f"Experiment input changed: {path}")
    if config["width"] != WIDTH:
        raise ValueError("Expected 200 candidates")
    original = read_json(ROOT / config["training"])
    original_families = {row["family"] for row in original}
    schedule = []
    before = sum(not row["target"] for row in original)
    changed = 0
    for row in original:
        row = {**row, "paths": list(row["paths"])}
        if not row["target"] and row["id"].startswith("breadth-catalog-"):
            changed += 1
            if changed % config["retention_period"]:
                slot = Random(f"{config['seed']}|{row['id']}").randrange(80)
                row["paths"].pop()
                row["paths"].insert(slot, row["source_leaf"])
                row["target"] = slot + 1
        schedule.append(row)
    replay = [row for row in read_json(ROOT / config["replay"]) if row["origin"] == "supplier"
              and row["target"] and row["family"] not in original_families]
    replay = replay[:config["replay_limit"]]
    for index, row in enumerate(replay):
        schedule.insert((index + 1) * (len(original) // len(replay)), row)
    for row in schedule:
        paths, target, leaf = row["paths"], row["target"], row["source_leaf"]
        if len(paths) != WIDTH or len(set(paths)) != WIDTH or (target and paths[target - 1] != leaf):
            raise ValueError("A rebalanced numeric menu is invalid")
        if not target and leaf in paths:
            raise ValueError("A withheld target is present")
    output = ROOT / config["output"]
    write_json(output, schedule)
    write_json(output.with_name(output.stem + "-manifest.json"), {
        "width": WIDTH, "new_shard_families": len(original_families), "retained_replay_groups": len(replay),
        "before_review_rows": before, "after_review_rows": sum(not row["target"] for row in schedule),
        "origin": Counter(row["origin"] for row in schedule), "sha256": digest(output)})


if __name__ == "__main__":
    main()
