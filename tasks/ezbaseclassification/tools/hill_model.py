"""Measure the permitted classifier across independent source-shaped product families."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from statistics import median
import sys
from time import monotonic

from baseline import LETTERS, PROMPT, prompt, summarize
from breadth_retrieval import normalized_rows
from framework.methodology.state import ROOT, digest, read_json, write_json
from retrieval_batch_trial import run_batch
from teacher import CATALOG, FOLDER, PROGRESS, RELEASE, update_current


OPTION_SYMBOLS = "ABCDEFGHIJKL"


def assert_inputs(config):
    for path, checksum in config["inputs"].items():
        if digest(ROOT / path) != checksum:
            raise ValueError(f"Frozen model experiment input changed: {path}")


def load_components(progress, adapter=None, *, device="auto"):
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog
    from runtime.ingest import Product
    from runtime.semantic import SemanticModel

    reference = progress["model"]
    return (Catalog(CATALOG), Product,
            SemanticModel(ROOT / reference["download_path"], reference, device=device, adapter=adapter))


def bounded_stop(entry, config, progress, reserve=20):
    rest = (datetime.fromisoformat(progress["deadline"]) - datetime.now(timezone.utc)).total_seconds()
    return min(entry + config["run_limit_seconds"], monotonic() + rest) - reserve


def diversity_order(source, limit, seed, excluded=()):
    """Use one article per family, balancing rare branches and independent fixture shapes."""
    occupied = set(excluded)
    positions = Counter()
    candidates = {}
    for row in source:
        if row["group"] in occupied:
            continue
        stratum = (row["group"], row["fixture_language"], row["format"], bool(row["expected"]))
        priority = sha256(f"{seed}|{row['id']}".encode()).digest()
        if stratum not in candidates or priority < candidates[stratum][0]:
            candidates[stratum] = (priority, row)
    pool = list(candidates.values())
    result = []
    while len(result) < limit and pool:
        def choice(item):
            priority, row = item
            branch = row["group"].split("/")[0]
            control = not bool(row["expected"])
            return (positions[("branch", branch)] + positions[("language", row["fixture_language"])] / 3
                    + positions[("format", row["format"])] / 3 + positions[("control", control)] / (1 if control else 5),
                    priority)

        _, row = min(pool, key=choice)
        occupied.add(row["group"])
        pool = [entry for entry in pool if entry[1]["group"] != row["group"]]
        result.append(row)
        positions.update([("branch", row["group"].split("/")[0]), ("language", row["fixture_language"]),
                          ("format", row["format"]), ("control", not bool(row["expected"]))])
    return result


def conversation(row, menu, instruction, product_type, catalog, *, symbols=LETTERS, unknown_choice_locales=()):
    product = product_type("synthetic", row["id"], row["id"], None, row["evidence"], row["language"])
    return prompt(product, catalog, menu, instruction, symbols=symbols, unknown_choice_locales=unknown_choice_locales)


def option_token_ids(model, symbols):
    for symbol in symbols:
        if symbol in model.tokens:
            continue
        forms = (symbol, " " + symbol, "\n" + symbol)
        tokens = [ids[0] for text in forms if len(ids := model.tokenizer.encode(text, add_special_tokens=False)) == 1]
        if not tokens:
            raise ValueError(f"No single-token encoding for choice {symbol}")
        model.tokens[symbol] = tokens
    return [model.tokens[symbol] for symbol in symbols]


def model_scores(model, encoded, menus, batch=False, *, symbols=LETTERS):
    torch = model.torch
    all_symbols = symbols + "X"
    options = option_token_ids(model, all_symbols)
    token_width = max(map(len, options))
    indices = torch.tensor([ids + ids[:1] * (token_width - len(ids)) for ids in
                            options], device=model.device)
    started = monotonic()
    with torch.inference_mode():
        if batch:
            logits = run_batch(model, encoded)
        else:
            if len(encoded) != 1:
                raise ValueError("Single forward pass accepts one encoded article")
            logits = model.model(**encoded[0], use_cache=False, logits_to_keep=1).logits[:, -1]
        values = logits[:, indices.flatten()].reshape(-1, len(all_symbols), token_width).amax(dim=-1).tolist()
    elapsed = monotonic() - started
    return [dict(zip(all_symbols, scores)) for scores in values], elapsed


def prediction(scores, menu, threshold):
    known = OPTION_SYMBOLS[:len(menu)]
    order = sorted(known + "X", key=scores.__getitem__, reverse=True)
    margin = scores[order[0]] - scores[order[1]]
    leaf = menu[known.index(order[0])] if order[0] in known and margin >= threshold else None
    return leaf, order[0], margin


def top_result(row, menu, scores, cutoff, elapsed):
    selected, answer, margin = prediction(scores, menu, cutoff)
    return {**{key: row[key] for key in ("id", "group", "expected", "format", "language", "fixture_language", "kind")},
            "prediction": selected, "answer": answer, "gap": margin, "menu": menu, "scores": scores,
            "seconds": elapsed}


def breakdown(results):
    splits = defaultdict(list)
    for row in results:
        splits["all"].append(row)
        splits[f"format::{row['format']}"].append(row)
        splits[f"language::{row['fixture_language']}"].append(row)
        splits[f"branch::{row['group'].split('/')[0]}"].append(row)
    return {key: summarize(rows) for key, rows in splits.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    entry = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    progress = read_json(PROGRESS)
    stop = bounded_stop(entry, config, progress)
    menu_index = {row["id"]: row["menus"][config["retrieval_policy"]]
                  for row in normalized_rows(config["menus"])}
    source_rows = normalized_rows(config["panel"])
    panel = diversity_order((row for row in source_rows if menu_index.get(row["id"])),
                            config["target_families"], config["seed"])
    instruction = PROMPT.read_text()
    update_current(phase=f"Loading the pinned model for up to {len(panel)} different product families")
    catalog, product_type, model = load_components(progress)
    panel = [(row, menu_index[row["id"]], model.encode(conversation(
        row, menu_index[row["id"]], instruction, product_type, catalog))) for row in panel]
    width = config["batch_width"]
    trial = []
    results = []
    panel_trace = FOLDER / "hill-model-baseline.jsonl"
    cutoff = config["threshold"]
    started = monotonic()
    start_encode = panel[0]
    model_scores(model, [start_encode[2]], [start_encode[1]])
    model_scores(model, [item[2] for item in panel[:width]], [item[1] for item in panel[:width]], batch=True)

    with panel_trace.open("x", encoding="utf-8") as stream:
        for offset in range(0, len(panel), width):
            cohort = panel[offset:offset + width]
            menus = [item[1] for item in cohort]
            if monotonic() >= stop:
                break
            probing = len(trial) < config["comparison_batches"]
            speed_gain = trial and all(item["same_choice"] for item in trial) and sum(
                item["batched_seconds"] for item in trial) < 0.9 * sum(item["single_seconds"] for item in trial)
            if probing or speed_gain:
                batch_scores, batch_time = model_scores(model, [item[2] for item in cohort], menus, batch=True)
            if probing or not speed_gain:
                singles = [model_scores(model, [encoded], [menu]) for _, menu, encoded in cohort]
                scores = [single[0][0] for single in singles]
                timings = [single[1] for single in singles]
            else:
                scores, timings = batch_scores, [batch_time / len(cohort)] * len(cohort)
            if probing:
                matches = [prediction(left, menu, cutoff)[:2] == prediction(right, menu, cutoff)[:2]
                           for left, right, menu in zip(scores, batch_scores, menus)]
                trial.append({"records": len(cohort), "same_choice": all(matches), "match_count": sum(matches),
                              "single_seconds": sum(timings), "batched_seconds": batch_time,
                              "maximum_logit_delta": max(abs(left[key] - right[key]) for left, right in
                                                         zip(scores, batch_scores) for key in left)})
            for (row, menu, _), logits, seconds in zip(cohort, scores, timings):
                result = top_result(row, menu, logits, cutoff, seconds)
                results.append(result)
                stream.write(json.dumps(result, ensure_ascii=False) + "\n")
            stream.flush()
            if probing or len(results) % 20 == 0:
                update_current(phase=f"Measured small-model predictions for {len(results)} independent families",
                               hill_metrics=breakdown(results)["all"], throughput_trial=trial, device=model.device)
    receipt = {"path": panel_trace.relative_to(ROOT).as_posix(), "sha256": digest(panel_trace)}
    document = {"summary": breakdown(results), "throughput_trial": trial, "device": model.device,
                "trace": receipt, "families": len(results), "target_families": len(panel),
                "settings": {"threshold": cutoff, "retrieval": config["retrieval_policy"]},
                "elapsed_seconds": round(monotonic() - started, 3),
                "rss_bytes": getrusage(RUSAGE_SELF).ru_maxrss,
                "median_seconds": median([row["seconds"] for row in results]) if results else None}
    write_json(FOLDER / "hill-model-baseline.json", document)
    update_current(phase=f"Completed the measured baseline for {len(results)} independent families",
                   hill_metrics=document["summary"]["all"], throughput_trial=trial, diagnostics=receipt,
                   resource_usage={"seconds": document["elapsed_seconds"], "rss_bytes": document["rss_bytes"]},
                   device=model.device)


if __name__ == "__main__":
    main()
