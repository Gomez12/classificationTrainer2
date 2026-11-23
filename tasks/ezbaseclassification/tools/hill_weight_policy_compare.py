"""Compare weight variants under an already frozen rank-aware decision rule."""

import argparse
from pathlib import Path
from time import monotonic

from baseline import summarize
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_evaluate import paired_measures
from hill_model import assert_inputs
from hill_rank_margin import choose, load_arm
from teacher import FOLDER, update_current


def identity(row):
    return row["id"], row["group"], row["expected"], row["menu"]


def hierarchy(rows):
    correct = {str(level): 0 for level in range(1, 5)}
    eligible = 0
    for row in rows:
        expected, predicted = row["expected"], row["prediction"]
        if predicted and predicted not in row["menu"]:
            raise ValueError("A prediction lies outside its validated catalog choices")
        if expected:
            eligible += 1
        if expected and predicted:
            for depth in range(1, 5):
                correct[str(depth)] += predicted.split("/")[:depth] == expected.split("/")[:depth]
    return {"eligible": eligible, "correct_by_level": correct}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    started = monotonic()
    panels = {name: load_arm(descriptor) for name, descriptor in config["arms"].items()}
    reference = panels["incumbent"]
    if any(list(map(identity, rows)) != list(map(identity, reference)) for rows in panels.values()):
        raise ValueError("The weights were evaluated on different cases or shortlists")
    decision = read_json(ROOT / config["policy_receipt"])["policies"]["ranked"]
    uniform = {"first": 1.0, "later": 1.0}
    adjusted = {}
    results = {}
    for name, rows in panels.items():
        if any(choose(row, uniform)["prediction"] != row["prediction"] for row in rows):
            raise ValueError("The scored arms do not share the original decision rule")
        adjusted[name] = [choose(row, decision) for row in rows]
        results[name] = {"uniform": summarize(rows), "rank_aware": summarize(adjusted[name]),
                         "uniform_hierarchy": hierarchy(rows), "rank_aware_hierarchy": hierarchy(adjusted[name])}
    reference = adjusted["incumbent"]
    report = {"policy": decision, "arms": results, "matched_families": len({row["group"] for row in reference}),
              "paired_rank_aware": {name: paired_measures(zip(reference, rows)) for name, rows in adjusted.items()},
              "new_model_forwards": 0, "seconds": monotonic() - started}
    output = FOLDER / f"{config['id']}.json"
    write_json(output, report)
    update_current(phase="Compared all three adapters under one frozen decision rule",
                   scores={"Matched supplier weights · fixed rank-aware rule": {k: v["rank_aware"] for k, v in results.items()}},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
