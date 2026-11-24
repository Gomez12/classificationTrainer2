"""Choose a selective order-check policy using archived development scores."""

import argparse
from itertools import product
import json
from pathlib import Path
from time import monotonic

from baseline import summarize
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_evaluate import paired_measures
from hill_model import assert_inputs, top_result
from hill_rank_margin import choose
from teacher import FOLDER, update_current


def trigger(row, policy):
    if not row["menu"]:
        return False
    mode = policy["trigger"]
    if mode == "reviews":
        return row["prediction"] is None
    if mode == "later_or_review":
        return row["prediction"] is None or row["answer"] != "A"
    if mode == "later_if_close":
        return row["prediction"] is None or (row["answer"] != "A" and row["gap"] <= 6.0)
    raise ValueError(f"Unregistered order trigger: {mode}")


def decide(baseline, reversed_row, policy, margins):
    if not trigger(baseline, policy):
        return baseline
    fraction = policy["reverse_weight"]
    logits = {symbol: (1 - fraction) * score + fraction * reversed_row["scores"][symbol]
              for symbol, score in baseline["scores"].items()}
    scores = top_result(baseline, baseline["menu"], logits, 0, baseline["seconds"] + reversed_row["seconds"])
    result = {**baseline, **choose(scores, margins)}
    if result["prediction"] and baseline["prediction"] is None and policy["guard_new"]:
        if reversed_row["answer"] != result["answer"]:
            return {**baseline, "seconds": result["seconds"]}
    return result


def evaluate(rows, rules, margins, quality_floor, control_floor, compute_ceiling):
    report = []
    for mode, fraction, guard_new in product(rules["triggers"], rules["reverse_weights"], rules["guard_new"]):
        policy = {"trigger": mode, "reverse_weight": fraction, "guard_new": guard_new}
        candidates = [decide(row["original"], row["reversed"], policy, margins) for row in rows]
        baseline = [row["original"] for row in rows]
        matched = sum(trigger(row, policy) for row in baseline)
        metrics = summarize(candidates)
        allowed = (metrics["correct"] >= quality_floor and metrics.get("reviewed", 0) >= control_floor
                   and matched / len(rows) <= compute_ceiling)
        report.append({"policy": policy, "metrics": metrics, "extra_forwards": matched, "passed": allowed,
                       "effects": paired_measures(zip(baseline, candidates))})
    admissible = (row for row in report if row["passed"])
    best = min(admissible, key=lambda row: (row["metrics"]["wrong"], -row["metrics"]["correct"],
                                           row["extra_forwards"]), default=None)
    return report, best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    started = monotonic()
    source = ROOT / config["trace"]["path"]
    with source.open(encoding="utf-8") as stream:
        cases = list(map(json.loads, stream))
    if len(cases) != config["trace"]["records"]:
        raise ValueError("Order comparison has different paired coverage")
    baseline = summarize(row["original"] for row in cases)
    table, selected = evaluate(cases, config["grid"], config["rank_margin_policy"], baseline["correct"],
                               baseline["reviewed"], config["extra_forward_fraction"])
    receipt = FOLDER / f"{config['id']}.json"
    write_json(receipt, {"baseline": baseline, "grid": table, "preferred": selected,
                         "records": len(cases), "seconds": monotonic() - started})
    scores = {"incumbent": baseline}
    if selected:
        scores["selection"] = selected["metrics"]
    update_current(phase="Measured selective option-order policies on fixed development decisions",
                   scores={"Hard DirtyInput · recorded selective options": scores},
                   hill_metrics={"rules measured": len(table), "paired products": len(cases)},
                   provenance={"path": receipt.relative_to(ROOT).as_posix(), "sha256": digest(receipt)}, device="cpu")


if __name__ == "__main__":
    main()
