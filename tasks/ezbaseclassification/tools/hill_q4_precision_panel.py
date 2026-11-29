"""Freeze a matched diagnostic panel for isolating a GGUF score shift."""

import argparse
from collections import Counter, defaultdict, deque
from hashlib import sha256
from pathlib import Path
from time import monotonic

from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_confidence_fit import rows
from hill_confidence_q4_shards import archive_unit
from hill_model import assert_inputs
from teacher import FOLDER, update_current


def match_type(q4):
    expected, before, after = q4["expected"], q4["baseline_prediction"], q4["prediction"]
    if not expected:
        return "control same" if before == after else "control changed"
    if before == after:
        return "eligible same"
    if before == expected:
        return "Float32 exact only"
    if after == expected:
        return "Q4 exact only"
    return "eligible other difference"


def select(cases, seed, count):
    grouped = defaultdict(list)
    for case in cases:
        if case["scores"]:
            grouped[match_type(case)].append(case)
    buckets = {
        name: deque(sorted(items, key=lambda row: sha256(f"{seed}|{row['id']}".encode()).digest()))
        for name, items in grouped.items()
    }
    fields = deque(sorted(buckets))
    results, used = [], set()
    while fields and len(results) < count:
        name = fields.popleft()
        values = buckets[name]
        while values:
            row = values.popleft()
            if row["group"] in used:
                continue
            used.add(row["group"])
            results.append(row)
            break
        if values:
            fields.append(name)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    began = monotonic()
    panels = {}
    for scope, filename in config["q4_receipts"].items():
        run = read_json(ROOT / filename)
        if len(run["cohorts"]) != 1:
            raise ValueError("Expected one matched Q4 unit per source measurement")
        entry, = run["cohorts"].values()
        float32 = read_json(ROOT / entry["float32_source"])
        if float32["panel"] != entry["panel"]:
            raise ValueError("The Q4 input panel differs from the matched Float32 archive")
        selected = select(rows(entry["accepted"]), config["seed"], config["per_scope"])
        ids = {row["id"] for row in selected}
        inputs = [row for row in rows(entry["panel"]) if row["id"] in ids]
        if len(inputs) != config["per_scope"]:
            raise ValueError("The exact compact diagnostic panel could not be constructed")
        archived = archive_unit(f"{config['id']}-{scope}", inputs, float32, entry["float32_source"])
        panels[scope] = {
            "float32": archived,
            "q4": persist(FOLDER / f"{config['id']}-{scope}-q4.jsonl.gz", selected),
            "comparison_types": Counter(match_type(row) for row in selected),
            "original_q4_receipt": filename, "backend": run["backend"],
        }
    path = FOLDER / f"{config['id']}.json"
    write_json(path, {
        "scopes": panels, "purpose": "diagnostic selection conditioned on observed backend comparisons",
        "records": sum(item["float32"]["articles"] for item in panels.values()),
        "new_model_forwards": 0, "seconds": monotonic() - began,
    })
    update_current(phase="Prepared matched source and Float32 choices for the GGUF precision diagnostic",
                   hill_metrics={scope: entry["float32"]["articles"] for scope, entry in panels.items()},
                   provenance={"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)}, device="cpu")


if __name__ == "__main__":
    main()
