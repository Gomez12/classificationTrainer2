"""Measure paired exact and review quality across catalog branches and languages."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean
from time import perf_counter

from framework.methodology.state import ROOT, read_json, write_json
from teacher_context_prior import verify
from teacher_explicit_review import update
from teacher_five_scope import decision
from teacher_wide_order_stability import pair


def rows(config, source, descriptor, books):
    path = descriptor["path"]
    if path not in books:
        books[path] = read_json(ROOT / path)
    book = books[path]
    adapter = descriptor["arm"]
    if (book["catalog"], book["width"], book["adapters"][adapter]) != (
            config["catalog_version"], config["width"], descriptor["adapter"]):
        raise ValueError("Catalog, menu width or adapter fingerprint differs")
    panel = descriptor["panel"]
    board = pair(book["panels"][panel]["cases"], book["panels"][panel+"-alternate"]["cases"], adapter, .5)
    if any(any(saved[field] != item[field] for field in ("id", "paths", "expected"))
           for item, saved in zip(source, board, strict=True)):
        raise ValueError("Evidence identities, labels or original candidate positions differ")
    return board


def summaries():
    return Counter(eligible=0, exact=0, wrong=0, abstained=0, controls=0, reviewed=0, offered=0)


def assess(config, entry, books):
    source = read_json(ROOT / entry["source"])
    alignment = {name:rows(config, source, spec, books) for name,spec in entry["arms"].items()}
    metrics = {name:summaries() for name in alignment}
    cuts = defaultdict(lambda: defaultdict(lambda: {name:summaries() for name in alignment}))
    family_counts = {name:defaultdict(list) for name in alignment}
    differences = []
    for index, sample in enumerate(source):
        expected = sample["expected"]
        family = sample.get("family") or (expected.rsplit("/",1)[0] if expected else sample["id"])
        branch = family.split("/")[0] if expected else "review"
        language = sample["language"]
        format_name = sample.get("format") or sample.get("source_shape") or "unspecified"
        outcomes = {}
        for arm, rule in alignment.items():
            row = rule[index]
            outcome = decision(row)
            outcomes[arm] = outcome
            for target in (metrics[arm], cuts["branch"][branch][arm], cuts["language"][language][arm],
                           cuts["format"][format_name][arm]):
                update(target, expected, outcome)
                target.update(offered=bool(expected and expected in row["paths"]))
            if expected:
                family_counts[arm][family].append(expected == outcome)
        if len(set(outcomes.values())) > 1:
            differences.append({"id":sample["id"],"expected":expected,"family":family,"outcomes":outcomes})
    family_exact = {arm:fmean(map(fmean, records.values())) for arm,records in family_counts.items()
                    if records}
    branch_exact = {}
    for arm in alignment:
        eligible_metrics = [cues[arm] for cuts_per_branch,cues in cuts["branch"].items() if cuts_per_branch != "review"]
        branch_exact[arm] = fmean(stat["exact"]/stat["eligible"] for stat in eligible_metrics) if eligible_metrics else 0.
    return {"metrics":metrics,"families":len(next(iter(family_counts.values()))),
            "branches":len(cuts["branch"])-int("review" in cuts["branch"]),
            "group_weighted_exact":family_exact,"branch_macro_exact":branch_exact,
            "breakdowns":cuts,"cases":len(source),"changes":differences}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = read_json(parser.parse_args().config)
    verify(config)
    started = perf_counter()
    books = {}
    cohorts = {name:assess(config, entry, books) for name,entry in config["cohorts"].items()}
    write_json(ROOT/config["output"], {
        "cohorts":cohorts,"paired_cases":sum(group["cases"] for group in cohorts.values()),
        "seconds":perf_counter()-started,
    })


if __name__ == "__main__":
    main()
