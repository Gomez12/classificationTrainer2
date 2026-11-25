"""Append distinct-family native replay to a guarded context curriculum."""

import argparse
from collections import Counter
from pathlib import Path
from time import monotonic

from breadth_retrieval import normalized_rows
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_evaluate import verify_checkpoint
from hill_model import assert_inputs, diversity_order
from teacher import FOLDER, update_current


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    checkpoint = verify_checkpoint(config["checkpoint"])
    used = {row["id"] for row in read_json(checkpoint / "training.json")["events"]}
    guard = read_json(ROOT / config["guard"])
    blocked_families, blocked_leaves = set(guard["family_ids"]), set(guard["blocked_leaves"])
    original = list(normalized_rows(config["curriculum"]))
    reserved = {r["group"] for r in original if r.get("training_variant") == "native caption corroborated"}
    parent = [r for r in normalized_rows(config["native_parent"]) if r["id"] in used and r["expected"]
              and r.get("training_variant") == "native caption corroborated"]
    if any(r["group"] in blocked_families or r["expected"] in blocked_leaves or
           r["expected"].rpartition("/")[0] != r["group"] for r in parent):
        raise ValueError("Previously fitted replay must still satisfy the current protected split")
    available = {r["group"] for r in parent} - reserved
    chosen = diversity_order(parent, len(available), config["seed"], excluded=reserved)
    replay = [{**r, "id": f"native-context-replay-{i:04}", "prior_training_id": r["id"],
               "exposure": "explicit previous fit replay"} for i, r in enumerate(chosen, 1)]
    if len(chosen) != len(available) or len(chosen) < config["min_replay_families"]:
        raise ValueError("The replay quota does not cover the admitted native families")
    combined = original + replay
    ids = {r["id"] for r in combined}
    if len(ids) != len(combined) or ids & used:
        raise ValueError("Two current training rows share an identity")
    prefix = FOLDER / config["id"]
    report = {"dataset": persist(prefix.with_name(prefix.name + "-training.jsonl.gz"), combined),
              "native_replay": len(replay), "native_families": len(available | reserved), "native_sources":
              Counter(r["source"] for r in replay), "new_supplier_families": len(reserved),
              "new_supplier_examples": sum(r.get("training_variant") == "native caption corroborated" for r in original),
              "counts_by_format": Counter(r["format"] for r in replay), "seconds": monotonic() - started}
    output = prefix.with_suffix(".json")
    write_json(output, report)
    update_current(phase=f"Verified {len(replay)} explicit native replay examples and unchanged protected exclusions",
                   breadth_datasets={"training examples": len(combined), "native replay families": len(available)},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
