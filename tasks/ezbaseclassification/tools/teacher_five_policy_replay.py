"""Replay the verified experimental rules together on frozen numeric scores."""

import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter

from framework.methodology.state import ROOT, digest, read_json, write_json
from teacher_five_context_gate import ContextIndex, record
from teacher_five_order_policy import apply, order_summary
from teacher_five_power_context import PowerIndex
from teacher_five_scope import decision
from teacher_wide_numeric import Catalog, WIDTH
from teacher_wide_order_stability import pair


def choose(sample, baseline, agreement, context, power):
    reason, contextual = context.inspect(sample["evidence"], sample["language"], sample["paths"])
    motor = power.propose(sample["evidence"], sample["language"], sample["paths"])
    if reason != "baseline" and motor is not None and contextual != motor:
        return baseline, "cohort proof conflict"
    if reason != "baseline":
        return contextual, reason
    if motor is not None:
        return motor, "typed motor"
    return agreement, "order agreement" if agreement != baseline else "reference"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = read_json(parser.parse_args().config)
    for filename, checksum in config["inputs"].items():
        if digest(ROOT / filename) != checksum:
            raise ValueError(f"Input changed: {filename}")
    started = perf_counter()
    catalog = Catalog(ROOT / config["catalog"])
    context, power = ContextIndex(catalog), PowerIndex(catalog)
    book = {}
    reports = {}
    for name, cohort in config["cohorts"].items():
        source = read_json(ROOT / cohort["source"])
        if cohort["scores"] not in book:
            book[cohort["scores"]] = read_json(ROOT / cohort["scores"])
        scores = book[cohort["scores"]]
        if (scores["width"], scores["catalog"]) != (WIDTH, catalog.version) or scores["adapters"]["reference"] != config["reference"]:
            raise ValueError("The replay board changed its catalog, width, or reference checkpoint")
        panel = cohort["panel"]
        original = scores["panels"][panel]["cases"]
        alternate = scores["panels"][panel + "-alternate"]["cases"]
        outcomes = pair(original, alternate, "reference", .5)
        baseline_counts, candidate_counts, activations = Counter(), Counter(), Counter()
        changes = []
        for sample, first, second, aligned in zip(source, original, alternate, outcomes, strict=True):
            if any(sample[key] != aligned[key] for key in ("id", "expected", "paths")):
                raise ValueError("The frozen scoring input changed")
            before = decision(aligned)
            agreement, _ = apply(order_summary(first), order_summary(second), before, config["agreement"])
            after, reason = choose(sample, before, agreement, context, power)
            if after is not None and after not in sample["paths"]:
                raise ValueError("The experimental rules issued an unavailable path")
            record(baseline_counts, sample["expected"], before)
            record(candidate_counts, sample["expected"], after)
            activations[reason] += 1
            if before != after:
                changes.append({"id": sample["id"], "expected": sample["expected"],
                                "before": before, "after": after, "reason": reason})
        reports[name] = {"baseline": baseline_counts, "challenger": candidate_counts,
                         "activations": activations, "changes": changes, "cases": len(source)}
    seconds = perf_counter() - started
    count = sum(data["cases"] for data in reports.values())
    write_json(ROOT / config["output"], {"cohorts": reports, "seconds": seconds, "paired_cases": count,
                                        "cached_pairs_per_minute": 60 * count / seconds})


if __name__ == "__main__":
    main()
