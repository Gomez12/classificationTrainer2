"""Measure exact selection after discounting article-independent menu preferences."""

import argparse
from collections import Counter
from pathlib import Path
from statistics import fmean
from time import perf_counter

from framework.methodology.state import ROOT, digest, read_json, write_json
from teacher_five_scope import decision
from teacher_wide_numeric import Catalog, evaluate
from teacher_wide_order_stability import pair


def verify(config):
    for path, checksum in config["inputs"].items():
        if digest(ROOT / path) != checksum:
            raise ValueError(f"Input changed: {path}")


def process(config):
    verify(config)
    directory = ROOT / config["directory"]
    panels = {}
    loaded = {}
    for name, entry in config["cohorts"].items():
        rows = read_json(ROOT / entry["source"])
        key = entry["scores"]
        if key not in loaded:
            loaded[key] = read_json(ROOT / key)
        book = loaded[key]
        if book["adapters"]["reference"] != config["reference"] or book["width"] != config["width"]:
            raise ValueError("Incompatible cached reference")
        for suffix in ("", "-alternate"):
            panel = name + suffix
            cases = book["panels"][entry.get("panel", name) + suffix]["cases"]
            converted = []
            for source, score in zip(rows, cases, strict=True):
                if source["id"] != score["id"] or source["expected"] != score["expected"]:
                    raise ValueError("Reference case order changed")
                match = source["paths"] == score["paths"] if not suffix else set(source["paths"]) == set(score["paths"])
                if not match:
                    raise ValueError("Reference candidate menu changed")
                converted.append({**source, "paths": score["paths"], "evidence": ""})
            target = directory / f"{panel}-neutral.json"
            write_json(target, converted)
            panels[panel] = target.relative_to(ROOT).as_posix()
    evaluate({**config, "panels": panels}, Catalog(ROOT / config["catalog"]))


def rank(row):
    values = row["scores"]["reference"]
    return row["paths"][max(range(1, len(values)), key=values.__getitem__) - 1]


def summarize(cases, setting):
    policy, weight, clip = setting
    counts = Counter(eligible=0, exact=0, wrong=0, abstained=0, controls=0, reviewed=0)
    changes = []
    for row, prior, original, agreed in cases:
        scores = row["scores"]["combined"]
        proposed = original
        if policy != "reference" and (policy != "guarded" or not agreed or original is None):
            adjusted = [scores[0], *(value - weight * max(-clip, min(clip, bias))
                                      for value, bias in zip(scores[1:], prior, strict=True))]
            adjusted_row = {**row, "scores": {"combined": adjusted}}
            trial = decision(adjusted_row)
            if policy == "all" or policy == "guarded" or (policy == "issued" and original and trial) or (
                    policy == "review" and original is None):
                proposed = trial
        expected = row["expected"]
        if expected:
            counts.update(eligible=1, exact=proposed == expected, wrong=proposed not in (None, expected),
                          abstained=proposed is None, candidate_available=expected in row["paths"])
        else:
            counts.update(controls=1, reviewed=proposed is None)
        if proposed != original:
            changes.append({"id": row["id"], "expected": expected, "before": original, "after": proposed})
    return {"setting": setting, "metrics": counts, "changes": changes}


def analyze(config):
    verify(config)
    started = perf_counter()
    neutral = read_json(ROOT / config["output"])
    if neutral["adapters"]["reference"] != config["reference"]:
        raise ValueError("The neutral logits use a different checkpoint")
    results = {}
    inputs = {}
    seen = set()
    for name, entry in config["cohorts"].items():
        if entry["scores"] not in inputs:
            inputs[entry["scores"]] = read_json(ROOT / entry["scores"])
        reference = inputs[entry["scores"]]
        if (reference["catalog"], reference["width"], reference["adapters"]["reference"]) != (
                neutral["catalog"], neutral["width"], config["reference"]):
            raise ValueError("Incompatible prior and article scores")
        key = entry.get("panel", name)
        original, alternate = [reference["panels"][key + suffix]["cases"] for suffix in ("", "-alternate")]
        cases = pair(original, alternate, "reference", .5)
        empty = pair(*(neutral["panels"][name + suffix]["cases"] for suffix in ("", "-alternate")), "reference", .5)
        aligned = []
        for first, second, article, control in zip(original, alternate, cases, empty, strict=True):
            if any(article[k] != control[k] for k in ("id", "expected", "paths")):
                raise ValueError("Neutral score aligned to a different candidate menu")
            if article["id"] in seen:
                raise ValueError("A case was selected multiple times")
            seen.add(article["id"])
            blank = control["scores"]["combined"][1:]
            center = fmean(blank)
            aligned.append((article, [value - center for value in blank],
                            decision(article), rank(first) == rank(second)))
        results[name] = [summarize(aligned, setting)
                         for setting in [["reference", 0., 0.], *config["settings"]]]
    elapsed = perf_counter() - started
    write_json(ROOT / config["result"], {"cohorts": results, "paired_cases": len(seen),
                                         "seconds": elapsed + neutral["seconds"], "analysis_seconds": elapsed})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    arguments = parser.parse_args()
    config = read_json(arguments.config)
    process(config)
    analyze(config)


if __name__ == "__main__":
    main()
