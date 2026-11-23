"""Fit and check a deterministic decision margin by shortlisted option position."""

import argparse
from itertools import product
import json
from math import ceil
from pathlib import Path
from time import monotonic

from baseline import summarize
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_model import assert_inputs, prediction
from teacher import FOLDER, update_current


def choose(row, policy):
    if not row["menu"]:
        return row
    threshold = policy["first"] if row["answer"] == "A" else policy["later"]
    leaf, _, _ = prediction(row["scores"], row["menu"], threshold)
    return {**row, "prediction": leaf}


def load_arm(descriptor):
    path = ROOT / descriptor["path"]
    if digest(path) != descriptor["sha256"]:
        raise ValueError("The evaluated score trace changed after freezing")
    with path.open(encoding="utf-8") as stream:
        rows = [json.loads(line)[descriptor["arm"]] for line in stream]
    if len(rows) != descriptor["records"] or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Need a complete, uniquely identified score trace")
    return rows


def measure(rows, policy):
    return summarize(choose(row, policy) for row in rows)


def select(rows, policies, minimum_exact):
    admissible = []
    for policy in policies:
        scores = measure(rows, policy)
        if scores["correct"] >= minimum_exact:
            admissible.append((policy, scores))
    if not admissible:
        raise ValueError("No decision policy retained the declared exact coverage floor")
    return min(admissible, key=lambda result: (result[1]["wrong"], -result[1]["correct"],
                                               result[0]["first"] + result[0]["later"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    started = monotonic()
    reference = {"first": 1.0, "later": 1.0}
    groups = {name: load_arm(value) for name, value in config["panels"].items()}
    development = groups["development"]
    if any(choose(row, reference)["prediction"] != row["prediction"] for row in development):
        raise ValueError("Cached predictions do not reproduce the fixed selection rule")
    minimum = ceil(config["retained_exact_fraction"] * summarize(development)["correct"])
    grids = config["margins"]
    uniform, _ = select(development, ({"first": margin, "later": margin} for margin in grids), minimum)
    ranked, _ = select(development, ({"first": first, "later": later}
                                    for first, later in product(grids, repeat=2) if first <= later), minimum)
    policies = {"reference": reference, "uniform": uniform, "ranked": ranked}
    scores = {name: {mode: measure(rows, policy) for mode, policy in policies.items()} for name, rows in groups.items()}
    result = {"policies": policies, "scores": scores, "development_minimum_exact": minimum,
              "rescored_records": sum(map(len, groups.values())), "new_model_forwards": 0, "seconds": monotonic() - started}
    output = FOLDER / f"{config['id']}.json"
    write_json(output, result)
    update_current(phase="Compared fixed and rank-aware margins on recorded scores",
                   hill_metrics={"first choice margin": ranked["first"], "later choice margin": ranked["later"],
                                 "rescored records": result["rescored_records"]},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
