"""Measure which neutral menu forwards can be skipped safely."""

import argparse
from collections import Counter
from pathlib import Path
from statistics import fmean
from time import perf_counter

from framework.methodology.state import ROOT, read_json, write_json
from teacher_context_prior import rank, summarize, verify
from teacher_five_order_policy import apply, order_summary
from teacher_five_scope import decision
from teacher_wide_order_stability import pair


def needs_neutral(row, original, weight, clip, class_margin=.5, review_margin=1.5):
    if original is None:
        return False
    review, *leaves = row["scores"]["combined"]
    lead, runner = sorted(leaves, reverse=True)[:2]
    maximum = weight * clip
    return lead - runner <= 2 * maximum - class_margin and runner + maximum >= review + review_margin


def case_row(row, prior, original, agreed):
    center = fmean(prior)
    return row, [score - center for score in prior], original, agreed


def with_agreement(cases, previous, changes):
    metrics = Counter(eligible=0, exact=0, wrong=0, abstained=0, controls=0,
                      reviewed=0, candidate_available=0)
    evidence = []
    reranked = {row["id"]: row["after"] for row in changes}
    for row, _, original, _ in cases:
        revised = reranked.get(row["id"], previous[row["id"]])
        expected = row["expected"]
        if expected:
            metrics.update(eligible=1, exact=revised == expected, wrong=revised not in (None, expected),
                           abstained=revised is None, candidate_available=expected in row["paths"])
        else:
            metrics.update(controls=1, reviewed=revised is None)
        if original != revised:
            evidence.append({"id": row["id"], "expected": expected, "before": original, "after": revised})
    return {"metrics": metrics, "changes": evidence}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = read_json(parser.parse_args().config)
    verify(config)
    started = perf_counter()
    results = {}
    books = {}
    selected = config["setting"]
    if selected[0] != "issued":
        raise ValueError("The exact forward bound is for issued-only reranking")
    for config_name in config["replay_configs"]:
        base = read_json(ROOT / config_name)
        neutral = read_json(ROOT / base["output"])
        board = {}
        for panel, entry in base["cohorts"].items():
            path = entry["scores"]
            if path not in books:
                books[path] = read_json(ROOT / path)
            source = books[path]
            if neutral["adapters"]["reference"] != source["adapters"]["reference"]:
                raise ValueError("Neutral scores and article scores use different references")
            key = entry.get("panel", panel)
            first, second = [source["panels"][key + suffix]["cases"] for suffix in ("", "-alternate")]
            null, alt = [neutral["panels"][panel + suffix]["cases"] for suffix in ("", "-alternate")]
            merged, blind = pair(first, second, "reference", .5), pair(null, alt, "reference", .5)
            full, gated, single = [], [], []
            previous = {}
            counts = Counter(seen=0, needs_neutral=0, issued=0)
            for row, a, b, n, avg in zip(merged, first, second, null, blind, strict=True):
                if any(row[field] != avg[field] for field in ("id", "expected", "paths")):
                    raise ValueError("Neutral candidate positions changed")
                original = decision(row)
                previous[row["id"]] = apply(order_summary(a), order_summary(b), original,
                                            config["agreement"])[0]
                agreed = rank(a) == rank(b)
                compute = needs_neutral(row, original, selected[1], selected[2])
                counts.update(seen=1, needs_neutral=compute, issued=original is not None)
                adjusted = case_row(row, avg["scores"]["combined"][1:], original, agreed)
                full.append(adjusted)
                gated.append(adjusted if compute else case_row(row, [0.] * len(row["paths"]), original, agreed))
                single.append(case_row(row, n["scores"]["reference"][1:], original, agreed))
            arms = {"reference": summarize(full, ["reference", 0., 0.]),
                    "two-neutral": summarize(full, selected), "one-neutral": summarize(single, selected),
                    "bounded-two-neutral": summarize(gated, selected)}
            if arms["two-neutral"] != arms["bounded-two-neutral"]:
                raise ArithmeticError("The exact algebraic bound changed a decision")
            arms["previous-agreement"] = with_agreement(full, previous, [])
            arms["combined"] = with_agreement(full, previous, arms["two-neutral"]["changes"])
            board[panel] = {"counts": counts, "arms": arms}
        results[base["id"]] = board
    write_json(ROOT / config["output"], {"replays": results, "seconds": perf_counter() - started})


if __name__ == "__main__":
    main()
