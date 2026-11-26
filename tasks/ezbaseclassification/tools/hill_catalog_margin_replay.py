"""Replay fixed rank-aware decision margins on verified model scores."""

import argparse
from itertools import product
from pathlib import Path
from time import monotonic

from baseline import summarize
from breadth_retrieval import normalized_rows
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_evaluate import paired_measures
from hill_model import assert_inputs
from hill_rank_margin import choose
from teacher import FOLDER, update_current


def compare(rows, policy):
    after = [choose(row, policy) for row in rows]
    result = summarize(after)
    return result, after


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    started = monotonic()
    descriptor = config["panel"]
    rows = list(normalized_rows(descriptor))
    if len(rows) != descriptor["records"] or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("The frozen replay panel is incomplete or repeats a fixture")
    reference = config["reference_policy"]
    baseline = summarize(rows)
    if any(choose(row, reference)["prediction"] != row["prediction"] for row in rows):
        raise ValueError("The declared reference policy does not reproduce the frozen predictions")

    trials = []
    if "candidate_policy" in config:
        selected = config["candidate_policy"]
    else:
        grid = config["grid"]
        for first, later in product(grid["first"], grid["later"]):
            policy = {"first": first, "later": later}
            result, _ = compare(rows, policy)
            trials.append({"policy": policy, "scores": result})
        safe = [item for item in trials if item["scores"]["correct"] >= baseline["correct"]
                and item["scores"]["wrong"] <= baseline["wrong"]
                and item["scores"]["reviewed"] >= baseline["reviewed"]]
        selected = min(safe, key=lambda item: (
            -item["scores"]["correct"], item["scores"]["wrong"],
            sum(abs(value - reference[key]) for key, value in item["policy"].items())))["policy"]
    challenger, after = compare(rows, selected)
    pairs = list(zip(rows, after, strict=True))
    changes = [{"id": before["id"], "group": before["group"], "expected": before["expected"],
                "reference": before["prediction"], "challenger": scored["prediction"],
                "answer": before["answer"], "gap": before["gap"]}
               for before, scored in pairs if before["prediction"] != scored["prediction"]]
    output = FOLDER / f"{config['id']}.json"
    write_json(output, {"baseline": baseline, "challenger": challenger, "reference": reference,
                        "selected": selected, "grid": trials, "panel": descriptor,
                        "groups": len({row["group"] for row in rows}), "paired": paired_measures(pairs),
                        "changes": changes, "new_model_forwards": 0, "seconds": monotonic() - started})
    update_current(phase=f"Replayed decision margins on {len(rows):,} fixed score pairs",
                   hill_metrics={"reference exact": baseline["correct"], "candidate exact": challenger["correct"],
                                 "changed decisions": len(changes)},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


if __name__ == "__main__":
    main()
