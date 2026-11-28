"""Test a distinct model-choice margin relative to the explicit review option."""

import argparse
from collections import Counter
from itertools import product
from pathlib import Path
from time import monotonic

from baseline import LETTERS, summarize
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_evaluate import paired_measures
from hill_model import assert_inputs
from hill_rank_margin import choose, load_arm
from teacher import FOLDER, update_current


def support(row):
    if not row["prediction"]:
        return None
    symbol = LETTERS[row["menu"].index(row["prediction"])]
    return row["scores"][symbol] - row["scores"]["X"]


def approved(row, value, policy):
    return value is None or value >= (policy["first"] if row["answer"] == "A" else policy["later"])


def measures(rows, policy):
    paired, changes = [], []
    for row, value in rows:
        revised = row if approved(row, value, policy) else {**row, "prediction": None}
        paired.append((row, revised))
        if revised is not row and len(changes) < 15:
            changes.append({"id": row["id"], "expected": row["expected"], "previous": row["prediction"],
                            "option": row["answer"], "margin_against_review": round(value, 4)})
    return {"baseline": summarize(row for row, _ in paired), "candidate": summarize(row for _, row in paired),
            "paired": paired_measures(paired), "examples": changes}


def choose_floor(cohorts, grid):
    development = [entry for rows in cohorts.values() for entry in rows]
    candidates = []
    for first, later in product(grid, repeat=2):
        policy = {"first": first, "later": later}
        counts = Counter()
        for row, margin in development:
            if approved(row, margin, policy):
                continue
            status = ("exact withheld" if row["expected"] == row["prediction"] else
                      "wrong withheld" if row["expected"] else "unsupported withheld")
            counts[status] += 1
        if not counts["exact withheld"]:
            candidates.append((counts["wrong withheld"] + counts["unsupported withheld"], policy))
    if not candidates:
        raise ValueError("No score floor preserves the recorded development exact choices")
    return min(candidates, key=lambda item: (-item[0], sum(item[1].values()), item[1]["first"]))[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    groups = {}
    for name, descriptor in config["cohorts"].items():
        rows = load_arm(descriptor["trace"])
        if any(choose(row, config["rank_margins"])["prediction"] != row["prediction"] for row in rows):
            raise ValueError("The current rank-aware policy does not reproduce the stored model output")
        groups[name] = [(row, support(row)) for row in rows]
    development = {name: rows for name, rows in groups.items() if config["cohorts"][name]["selection"]}
    floor = choose_floor(development, config["margin_grid"])
    metrics = {name: measures(rows, floor) for name, rows in groups.items()}
    report = FOLDER / f"{config['id']}.json"
    write_json(report, {"policy": floor, "development_cohorts": list(development), "cohorts": metrics,
                        "seconds": monotonic() - started, "new_model_forwards": 0})
    update_current(phase="Checked a model score floor against independent review and exact outcomes",
                   hill_metrics=floor, provenance={"path": report.relative_to(ROOT).as_posix(),
                                                  "sha256": digest(report)}, device="cpu")


if __name__ == "__main__":
    main()
