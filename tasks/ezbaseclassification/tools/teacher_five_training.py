"""Mix existing independent 200-choice training families for a bounded LoRA fit."""

from collections import Counter
import argparse
from math import ceil
from pathlib import Path
from random import Random

from framework.methodology.state import ROOT, digest, read_json, write_json
from teacher_wide_numeric import Catalog, WIDTH


def build(config):
    for name, checksum in config["inputs"].items():
        if digest(ROOT / name) != checksum:
            raise ValueError(f"Input changed: {name}")
    catalog = Catalog(ROOT / config["catalog"])
    blocked = set(config["held_out_families"])
    available = [leaf for leaf in sorted(catalog.leaves) if leaf.rsplit("/", 1)[0] not in blocked]
    rng = Random(config["seed"])
    rows = {}
    for name in config["shards"]:
        for entry in read_json(ROOT / name):
            family = entry["family"]
            if family in blocked:
                continue
            alternatives = [path for path in entry["paths"] if path.rsplit("/", 1)[0] not in blocked]
            rng.shuffle(alternatives)
            candidates = list(dict.fromkeys(alternatives))
            present = set(candidates)
            while len(candidates) < WIDTH:
                leaf = rng.choice(available)
                if leaf not in present:
                    candidates.append(leaf)
                    present.add(leaf)
            expected = entry["source_leaf"] if entry["target"] else None
            if expected and expected not in present:
                raise ValueError(f"Missing expected path for {entry['id']}")
            if expected:
                candidates.remove(expected)
                # Half of supervised choices stay near the top, with the rest distributed across all bands.
                band = rng.choices([(0, 12), (12, 48), (48, 100), (100, 200)], weights=(50, 30, 12, 8))[0]
                position = rng.randrange(*band)
                candidates.insert(position, expected)
            else:
                position = -1
            rows.setdefault(entry["id"], {**entry, "paths": candidates, "target": position + 1})
    ordered = list(rows.values())
    rng.shuffle(ordered)
    if len(ordered) < config["minimum_groups"]:
        raise ValueError("Independent training examples below the configured minimum")
    path = ROOT / config["output"]
    write_json(path, ordered)
    write_json(path.with_name("training-manifest.json"), {
        "path": config["output"], "sha256": digest(path), "width": WIDTH,
        "records": len(ordered), "families": len({row["family"] for row in ordered}),
        "languages": Counter(row["language"] for row in ordered),
        "formats": Counter(row["format"] for row in ordered),
        "origins": Counter(row["origin"] for row in ordered),
        "targets": Counter("review" if not row["target"] else "1-12" if row["target"] <= 12 else
                           f"{ceil(row['target'] / 50) * 50 - 49}-{ceil(row['target'] / 50) * 50}"
                           for row in ordered),
        "held_out_families": len(blocked),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    build(read_json(parser.parse_args().config))


if __name__ == "__main__":
    main()
