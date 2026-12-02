"""Compare a third numeric menu order on cases with order disagreement or review."""

import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter

from framework.methodology.state import ROOT, read_json, write_json
from teacher_context_prior import verify
from teacher_explicit_review import ExplicitReview, update
from teacher_five_order_policy import apply, order_summary
from teacher_five_scope import decision
from teacher_wide_numeric import Catalog, evaluate
from teacher_wide_order_stability import pair, rotate


ARMS = ("previous", "uncertain-mean", "review-recovery")


def joined(config, entry, catalog, guard):
    articles = read_json(ROOT / entry["source"])
    scorebook = read_json(ROOT / entry["scores"])
    if (scorebook["catalog"], scorebook["width"], scorebook["adapters"]["reference"]) != (
            catalog.version, config["width"], config["reference"]):
        raise ValueError("The cached two-order baseline does not match the candidate")
    panel = entry["panel"]
    first, second = [scorebook["panels"][panel + suffix]["cases"] for suffix in ("", "-alternate")]
    blended = pair(first, second, "reference", .5)
    cases = []
    for article, a, b, combined in zip(articles, first, second, blended, strict=True):
        if any(article[field] != combined[field] for field in ("id", "paths", "expected")):
            raise ValueError("The baseline rows do not align")
        already = decision(combined)
        summaries = order_summary(a), order_summary(b)
        explicit = guard.applies(article["evidence"], article["language"], article["paths"])
        previous = None if explicit else apply(*summaries, already, config["agreement"])[0]
        condition = (previous is None or summaries[0][0] != summaries[1][0]) and not explicit
        cases.append((article, a, b, combined, previous, condition, summaries))
    return cases


def compare(config, cases, third):
    active, class_vote, review_vote = config["agreement"]
    if active != "agreement":
        raise ValueError("Third order votes require the incumbent agreement thresholds")
    methods = ["previous", *config["settings"]]
    results = {arm: Counter(eligible=0, exact=0, wrong=0, abstained=0, controls=0, reviewed=0)
               for arm in methods}
    differences = {arm: [] for arm in methods}
    count = 0
    index = {row["id"]: row for row in third}
    for article, a, b, combined, previous, compute, summaries in cases:
        outcomes = {"previous": previous}
        for approach in config["settings"]:
            outcomes[approach] = previous
        if compute:
            new = index.pop(article["id"])
            count += 1
            if new["paths"] in (a["paths"], b["paths"]):
                raise ValueError("The third menu order repeats an earlier order")
            as_reference = {**combined, "scores": {"reference": combined["scores"]["combined"]}}
            averaged, = pair([as_reference], [new], "reference", 1/3)
            proposed = decision(averaged)
            if "uncertain-mean" in methods:
                outcomes["uncertain-mean"] = proposed
            if "review-recovery" in methods and previous is None and proposed:
                votes = [*summaries, order_summary(new)]
                if sum(path == proposed and c >= class_vote and r >= review_vote for path, c, r in votes) >= 2:
                    outcomes["review-recovery"] = proposed
        expected = article["expected"]
        for arm, outcome in outcomes.items():
            update(results[arm], expected, outcome)
            if outcome != previous:
                differences[arm].append({"id": article["id"], "expected": expected, "before": previous,
                                         "after": outcome})
    if index:
        raise ValueError("Unexpected extra scores")
    return {"cases": len(cases), "third_prompts": count, "metrics": results, "changes": differences}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = read_json(parser.parse_args().config)
    verify(config)
    started = perf_counter()
    if not set(config["settings"]) <= set(ARMS[1:]):
        raise ValueError("Unknown third-order strategy")
    catalog = Catalog(ROOT / config["catalog"])
    guard = ExplicitReview(catalog)
    joined_panels = {name: joined(config, panel, catalog, guard) for name, panel in config["cohorts"].items()}
    panels = {}
    directory = ROOT / config["directory"]
    for name, rows in joined_panels.items():
        selected = [entry[0] for entry in rows if entry[5]]
        if selected:
            path = directory / f"{name}-third.json"
            write_json(path, rotate(selected, config["third_seed"]))
            panels[name] = path.relative_to(ROOT).as_posix()
    score_path = directory / "scores.json"
    evaluate({**config, "panels": panels, "output": score_path.relative_to(ROOT).as_posix()}, catalog)
    scores = read_json(score_path)["panels"]
    cohorts = {name: compare(config, rows, scores[name]["cases"] if name in scores else [])
               for name, rows in joined_panels.items()}
    elapsed = perf_counter() - started
    count = sum(row["cases"] for row in cohorts.values())
    write_json(directory / "results.json", {
        "cohorts": cohorts, "paired_cases": count,
        "additional_prompts": sum(row["third_prompts"] for row in cohorts.values()),
        "seconds": elapsed, "paired_cases_per_minute": 60 * count / elapsed,
    })


if __name__ == "__main__":
    main()
