"""Test estimates of neutral menu logits that require no model forwards."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean
from time import perf_counter

from framework.methodology.state import ROOT, read_json, write_json
from teacher_context_prior import rank, summarize, verify
from teacher_five_scope import decision
from teacher_wide_order_stability import pair


def flatten(row):
    values = row["scores"]["reference"][1:]
    center = fmean(values)
    return [score - center for score in values]


def fit(rows, width, shrinkage):
    offsets = [0.] * width
    for row in rows:
        for index, value in enumerate(flatten(row)):
            offsets[index] += value / len(rows)
    counts = Counter()
    effects = defaultdict(float)
    for row in rows:
        for path, value, bias in zip(row["paths"], flatten(row), offsets, strict=True):
            branch = path.split("/", 1)[0]
            counts[branch] += 1
            effects[branch] += value - bias
    return {"positions": offsets, "branches": {key: value / (counts[key] + shrinkage)
                                                for key, value in effects.items()}}


def predict(model, first, second, use_branches):
    slots = model["positions"]
    alternate = dict(zip(second["paths"], slots, strict=True))
    branches = model["branches"] if use_branches else {}
    return [(value + alternate[path]) / 2 + branches.get(path.split("/", 1)[0], 0.)
            for path, value in zip(first["paths"], slots, strict=True)]


def open_tables(base):
    neutral = read_json(ROOT / base["output"])
    books = {}
    cohorts, targets = {}, {}
    for cohort, item in base["cohorts"].items():
        key = item["scores"]
        if key not in books:
            books[key] = read_json(ROOT / key)
        book = books[key]
        if neutral["adapters"]["reference"] != book["adapters"]["reference"]:
            raise ValueError("The article and neutral scores use different references")
        name = item.get("panel", cohort)
        first, other = [book["panels"][name + suffix]["cases"] for suffix in ("", "-alternate")]
        null, null_other = [neutral["panels"][cohort + suffix]["cases"] for suffix in ("", "-alternate")]
        for real, empty in zip(first + other, null + null_other, strict=True):
            if (real["id"], real["paths"]) != (empty["id"], empty["paths"]):
                raise ValueError("Proxy training and inference boards do not align")
        cohorts[cohort] = list(zip(first, other, pair(first, other, "reference", .5), strict=True))
        targets[cohort] = null + null_other
    return cohorts, targets


def compare(cohort, model, recipe, weight):
    adjusted = []
    for first, second, row in cohort:
        predicted = predict(model, first, second, recipe == "position-and-branch")
        center = fmean(predicted)
        adjusted.append((row, [score - center for score in predicted],
                         decision(row), rank(first) == rank(second)))
    outcome = summarize(adjusted, ["reference" if recipe == "reference" else "issued", weight, 8.])
    outcome["setting"] = [recipe, weight]
    return outcome


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = read_json(parser.parse_args().config)
    verify(config)
    started = perf_counter()
    base = read_json(ROOT / config["development_config"])
    cohorts, controls = open_tables(base)
    if config.get("frozen_config"):
        frozen, _ = open_tables(read_json(ROOT / config["frozen_config"]))
        development = fit([row for panel in controls.values() for row in panel], base["width"], config["shrinkage"])
        output = {key: [compare(cases, development, method, weight)
                       for method, weight in [["reference", 0.], *config["settings"]]]
                  for key, cases in frozen.items()}
    else:
        output = {}
        settings = [["reference", 0.], *config["settings"]]
        for name, cases in cohorts.items():
            sampled = [row for key, board in controls.items() if key != name for row in board]
            learned = fit(sampled, base["width"], config["shrinkage"])
            output[name] = [compare(cases, learned, method, weight) for method, weight in settings]
    write_json(ROOT / config["output"], {"cohorts": output, "seconds": perf_counter() - started,
                                          "paired_cases": sum(board[0]["metrics"]["eligible"] + board[0]["metrics"]["controls"]
                                                              for board in output.values())})


if __name__ == "__main__":
    main()
