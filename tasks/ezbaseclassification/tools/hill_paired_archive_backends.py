"""Compare saved F16 and MPS outcomes on identical protected archive inputs."""

import argparse
from collections import Counter
from itertools import islice
from pathlib import Path

from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_confidence_fit import rows
from hill_evaluate import paired_measures
from hill_preview_acceleration import comparisons
from hill_teacher_archive_error_analysis import classify_error
from hill_teacher_archive_replay import metrics


def compare(replays, previous, cases):
    observed = {}
    for replay in replays:
        for row in rows(replay["accepted"]):
            if row["id"] in observed:
                raise ValueError(f"Duplicated F16 output: {row['id']}")
            observed[row["id"]] = row
    equivalent, no_forward, mismatched = [], [], []
    for identity, current in observed.items():
        original, case = previous[identity], cases[identity]
        fields = ("group", "expected", "language", "fixture_language", "format")
        if any(original[key] != case[key] or current[key] != case[key] for key in fields):
            raise ValueError(f"Protected identity differs: {identity}")
        if any(original[key] != current[key] for key in ("menu", "reference_key")):
            mismatched.append(identity)
        elif current["reference_key"] is None:
            no_forward.append(current)
        else:
            equivalent.append(current)
    mps = [previous[row["id"]] for row in equivalent]
    paired, examples = comparisons(equivalent, previous)
    for example in examples:
        example["evidence"] = cases[example["id"]]["evidence"]
    changes = ((before, after) for before, after in zip(mps, equivalent, strict=True)
               if before["prediction"] != after["prediction"])
    changed_outputs = [
        {"id": before["id"], "expected": before["expected"], "mps": before["prediction"], "f16": after["prediction"],
         "mps_reason": before["reason"], "f16_reason": after["reason"],
         "evidence": cases[before["id"]]["evidence"]}
        for before, after in islice(changes, 12)
    ]
    return {
        "processed_pairs": len(observed),
        "model_forward_pairs": len(equivalent),
        "no_model_forward_pairs": len(no_forward),
        "no_forward_matching_path": sum(row["prediction"] == previous[row["id"]]["prediction"] for row in no_forward),
        "different_prompt_or_menu": mismatched,
        "f16_wall_seconds": sum(replay["seconds"] for replay in replays),
        "f16_forward_seconds": sum(row["seconds"] for row in equivalent),
        "matched": {"mps": metrics(mps), "f16": metrics(equivalent)},
        "stability": paired,
        "decision_transitions": paired_measures(zip(mps, equivalent, strict=True)),
        "errors": {key: Counter(error for row in arm if (error := classify_error(row)))
                   for key, arm in (("mps", mps), ("f16", equivalent))},
        "changed_outputs": changed_outputs,
        "examples": examples,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = read_json(args.config)
    path = ROOT / config["mps_comparison"]["path"]
    if digest(path) != config["mps_comparison"]["sha256"]:
        raise ValueError("The MPS comparison preparation changed")
    prep = read_json(path)
    if config["catalog"] != prep["catalog"] or config["corpus"] != prep["case_rows"]:
        raise ValueError("The paired comparison selects a different protected archive")
    corpus = {row["id"]: row for row in rows(prep["case_rows"])}
    original = {row["id"]: row for row in rows(prep["original_mps_scores"])}
    if corpus.keys() != original.keys():
        raise ValueError("The combined MPS reference does not cover the planned corpus")
    current = read_json(args.replay)
    replays = []
    for item in config["previous_replays"]:
        path = ROOT / item["path"]
        if digest(path) != item["sha256"]:
            raise ValueError("A previous F16 replay receipt changed")
        replays.append(read_json(path))
    replays.append(current)
    for replay in replays:
        if replay["backend"] != "f16-metal" or replay["source_archive"] != prep["case_rows"]:
            raise ValueError("A new result does not use the fixed F16 backend and corpus")
    write_json(args.output, {"current": compare([current], original, corpus),
                             "cumulative": compare(replays, original, corpus),
                             "catalog": prep["catalog"], "reference": prep["original_mps_scores"],
                             "comparison_tool_sha256": digest(Path(__file__))})


if __name__ == "__main__":
    main()
