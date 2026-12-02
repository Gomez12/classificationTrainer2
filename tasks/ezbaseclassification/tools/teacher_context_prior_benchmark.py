"""Measure GPU wall time for two-order numeric selection and blank-menu scoring."""

import argparse
import random
from pathlib import Path
from statistics import fmean, median
from time import perf_counter

from framework.methodology.state import ROOT, read_json, write_json
from teacher_context_prior import summarize, verify
from teacher_context_prior_cost import needs_neutral
from teacher_five_scope import decision
from teacher_wide_numeric import Catalog, load_model, logits
from teacher_wide_order_stability import pair


def score(model, ids, catalog, cases, batch_size):
    output = []
    for start in range(0, len(cases), batch_size):
        batch = cases[start:start + batch_size]
        values, _ = logits(model, batch, catalog)
        output.extend({**row, "scores": {"reference": columns}} for row, columns in
                      zip(batch, values[:, ids].tolist(), strict=True))
    return output


def timed(cuda, work):
    cuda.synchronize()
    start = perf_counter()
    result = work()
    cuda.synchronize()
    return result, perf_counter() - start


def run_pass(model, ids, catalog, first, second, batch_size):
    return pair(score(model, ids, catalog, first, batch_size),
                score(model, ids, catalog, second, batch_size), "reference", .5)


def revised(article_rows, prior_rows, setting):
    prior = {row["id"]: row["scores"]["combined"][1:] for row in prior_rows}
    cases = []
    for row in article_rows:
        blank = prior.get(row["id"], [0.] * len(row["paths"]))
        center = fmean(blank)
        cases.append((row, [value - center for value in blank], decision(row), False))
    return summarize(cases, setting)


def boards(config, catalog):
    groups = []
    for entry in config["benchmark_cohorts"]:
        source = read_json(ROOT / entry["source"])
        book = read_json(ROOT / entry["cached_scores"])
        if (book["adapters"]["reference"], book["catalog"], book["width"]) != (
                config["reference"], catalog.version, config["width"]):
            raise ValueError("Cached article score fingerprints changed")
        key = entry["panel"]
        scores, alternate = [book["panels"][key + suffix]["cases"] for suffix in ("", "-alternate")]
        triples = list(zip(source, scores, alternate, strict=True))
        for row, first, second in triples:
            if (row["id"] != first["id"] or row["id"] != second["id"]
                    or row["expected"] != first["expected"] or row["expected"] != second["expected"]
                    or row["paths"] != first["paths"] or set(first["paths"]) != set(second["paths"])):
                raise ValueError("Article identity or candidate menu changed")
        if "sample" in entry:
            indices = sorted(random.Random(config["sample_seed"]).sample(range(len(triples)), entry["sample"]))
            triples = [triples[index] for index in indices]
        actual = [row for row, _, _ in triples]
        rotated = [{**row, "paths": second["paths"]} for row, _, second in triples]
        archived = pair([first for _, first, _ in triples], [second for _, _, second in triples], "reference", .5)
        groups.append((actual, rotated, {row["id"]: decision(row) for row in archived}))
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = read_json(parser.parse_args().config)
    verify(config)
    started = perf_counter()
    catalog = Catalog(ROOT / config["catalog"])
    cohorts = boards(config, catalog)
    model, ids = load_model(config)
    model.model.eval()
    model.model.set_adapter("reference")
    cuda = model.torch.cuda
    setting = config["setting"]
    if setting[0] != "issued":
        raise ValueError("The mathematical forward bound is specific to issued-only selection")
    size = config["batch_size"]
    repeat_reports = []
    with model.torch.inference_mode():
        warmup = cohorts[0][0][:size]
        score(model, ids, catalog, warmup, size)
        score(model, ids, catalog, [{**row, "evidence": ""} for row in warmup], size)
        for index in range(config["repeats"]):
            cuda.reset_peak_memory_stats()
            totals = {"article_seconds": 0., "full_blank_seconds": 0., "bounded_blank_seconds": 0.,
                      "cases": 0, "bounded_blank_cases": 0, "baseline_replay_differences": [],
                      "decision_differences": [], "cohorts": []}
            for cohort_index, (first, second, archived) in enumerate(cohorts):
                original, elapsed = timed(cuda, lambda: run_pass(model, ids, catalog, first, second, size))
                totals["article_seconds"] += elapsed
                totals["cases"] += len(first)
                totals["baseline_replay_differences"].extend(
                    row["id"] for row in original if decision(row) != archived[row["id"]])
                selected = {row["id"] for row in original if needs_neutral(row, decision(row), *setting[1:])}
                totals["bounded_blank_cases"] += len(selected)
                measurements = {}
                arms = {"full": {row["id"] for row in first}, "bounded": selected}
                if (index + cohort_index) % 2:
                    arms = dict(reversed(arms.items()))
                for arm, keep in arms.items():
                    empty = [[{**row, "evidence": ""} for row in order if row["id"] in keep]
                             for order in (first, second)]
                    prior, blank_time = timed(cuda, lambda: run_pass(model, ids, catalog, *empty, size))
                    totals[f"{arm}_blank_seconds"] += blank_time
                    measurements[arm] = revised(original, prior, setting)
                full = {row["id"]: row["after"] for row in measurements["full"]["changes"]}
                bounded = {row["id"]: row["after"] for row in measurements["bounded"]["changes"]}
                totals["decision_differences"].extend(sorted(key for key in full.keys() | bounded.keys()
                                                              if full.get(key) != bounded.get(key)))
                totals["cohorts"].append(measurements)
            totals["peak_gpu_bytes"] = cuda.max_memory_allocated()
            repeat_reports.append(totals)
    report = {"repeats": repeat_reports, "seconds": perf_counter() - started,
              "paired_cases": sum(row["cases"] for row in repeat_reports),
              "full_prompt_count_per_repeat": 4 * repeat_reports[0]["cases"],
              "bounded_prompt_count_per_repeat": 2 * (repeat_reports[0]["cases"]
                                                     + repeat_reports[0]["bounded_blank_cases"]),
              "median_seconds": {
                  "article_only": median(row["article_seconds"] for row in repeat_reports),
                  "full": median(row["article_seconds"] + row["full_blank_seconds"] for row in repeat_reports),
                  "bounded": median(row["article_seconds"] + row["bounded_blank_seconds"] for row in repeat_reports),
              }}
    write_json(ROOT / config["benchmark_output"], report)


if __name__ == "__main__":
    main()
