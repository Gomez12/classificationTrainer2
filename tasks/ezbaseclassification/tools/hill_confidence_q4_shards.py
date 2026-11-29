"""Freeze bounded Q4 work units from matched Float32 confidence articles."""

import argparse
from collections import Counter
from hashlib import sha256
from math import ceil
from pathlib import Path
from time import monotonic

from baseline import summarize
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_confidence_fit import rows
from hill_model import assert_inputs
from teacher import FOLDER, update_current


def work_units(source, width, seed):
    groups = ceil(len(source) / width)
    ordered = sorted(source, key=lambda row: (
        row["fixture_language"], row["format"], bool(row["expected"]),
        sha256(f"{seed}|{row['id']}".encode()).digest(),
    ))
    return [ordered[start::groups] for start in range(groups)]


def archive_unit(key, unit, source, receipt):
    panel = persist(FOLDER / f"{key}-inputs.jsonl.gz", unit)
    chosen = {row["id"] for row in unit}
    matching = [row for row in rows(source["accepted"]) if row["id"] in chosen]
    if len(matching) != len(chosen):
        raise ValueError("The work unit omitted a matched Float32 forward")
    decisions = persist(FOLDER / f"{key}-float32.jsonl.gz", matching)
    path = FOLDER / f"{key}-matched-source.json"
    write_json(path, {
        **source, "panel": panel, "accepted": decisions, "original_score_receipt": receipt,
        "decision_metrics": summarize(matching), "new_model_forwards": 0,
    })
    return {
        "path": path.relative_to(ROOT).as_posix(), "sha256": digest(path), "articles": len(unit),
        "panel": panel, "accepted": decisions, "languages": Counter(row["fixture_language"] for row in unit),
        "formats": Counter(row["format"] for row in unit), "exact_targets": sum(bool(row["expected"]) for row in unit),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    began = monotonic()
    splits = {}
    for scope, receipts in config["receipts"].items():
        split, seen = {}, set()
        for name, receipt in receipts.items():
            source = read_json(ROOT / receipt)
            records = rows(source["panel"])
            for number, unit in enumerate(work_units(records, config["unit_size"], config["seed"]), start=1):
                at = {row["id"] for row in unit}
                if at.intersection(seen):
                    raise ValueError("The work units reuse an article identity")
                seen.update(at)
                key = f"{name}-{number}"
                split[key] = archive_unit(f"{config['id']}-{key}", unit, source, receipt)
        splits[scope] = {"units": split, "distinct_articles": len(seen)}
    path = FOLDER / f"{config['id']}.json"
    write_json(path, {"splits": splits, "new_model_forwards": 0, "seconds": monotonic() - began})
    update_current(phase="Froze bounded Q4 work units across the existing confidence input scopes",
                   hill_metrics={scope: split["distinct_articles"] for scope, split in splits.items()},
                   provenance={"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)}, device="cpu")


if __name__ == "__main__":
    main()
