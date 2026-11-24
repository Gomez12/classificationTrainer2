"""Measure a denser representation of the same catalog options and product evidence."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from statistics import median
from time import monotonic

from baseline import PROMPT, summarize
from breadth_retrieval import normalized_rows
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_evaluate import balanced_panel, paired_measures, verify_checkpoint, verify_panel_exposure
from hill_model import OPTION_SYMBOLS, assert_inputs, bounded_stop, conversation, load_components, model_scores, top_result
from hill_rank_margin import choose
from teacher import FOLDER, PROGRESS, update_current


def compact_prompt(messages, row, menu, catalog):
    body = json.loads(messages[1]["content"])
    for symbol, leaf in zip(OPTION_SYMBOLS, menu):
        requested = row["language"] if row["language"] != "und" else "nl-NL"
        locale = catalog.language(requested, leaf)
        names = catalog.labels(leaf, locale)[1:]
        if body["choices"][symbol] != " > ".join(names):
            raise ValueError("Compact layout requires the original locale and complete single-language captions")
        body["choices"][symbol] = " › ".join(names)
    encoded = json.dumps(body, ensure_ascii=False, separators=(",", ":"))
    return [messages[0], {"role": "user", "content": encoded.replace("<", "\\u003c").replace(">", "\\u003e")}]


def sample_units(config, checkpoint):
    cohorts = {}
    for label, data in config["cohorts"].items():
        records = {row["id"]: row for row in normalized_rows(data["panel"])}
        verify_panel_exposure(records, checkpoint)
        baseline = {}
        with (ROOT / data["trace"]["path"]).open(encoding="utf-8") as stream:
            for pair in map(json.loads, stream):
                row = pair[data["trace"]["arm"]]
                identity = row["id"]
                if identity not in records or row["expected"] != records[identity]["expected"]:
                    raise ValueError("The frozen compact-prompt panel does not match its incumbent trace")
                if identity in baseline:
                    raise ValueError("Duplicate incumbent row")
                if row["menu"]:
                    baseline[identity] = row["menu"]
        eligible = [records[identity] for identity in baseline if records[identity]["expected"]]
        controls = [records[identity] for identity in baseline if not records[identity]["expected"]]
        selection = balanced_panel(controls, config["seed"], data["controls"])
        selection += balanced_panel(eligible, config["seed"], data["products"])
        cohorts[label] = [(label, row, baseline[row["id"]]) for row in selection]
    return cohorts


def stats(rows):
    return {name: {
        **summarize(pair[name] for pair in rows),
        "median_tokens": median(pair[name]["tokens"] for pair in rows),
        "model_seconds": round(sum(pair[name]["seconds"] for pair in rows), 3),
    } for name in ("original", "compact")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    started = monotonic()
    progress = read_json(PROGRESS)
    stop = bounded_stop(started, config, progress, reserve=32)
    checkpoint = verify_checkpoint(config["adapter"])
    cohorts = sample_units(config, checkpoint)
    units = sum(map(len, cohorts.values()))
    if not units:
        raise ValueError("The prompt comparison has no matched article")
    instruction = PROMPT.read_text()
    catalog, product, model = load_components(progress, checkpoint.as_posix())
    output = FOLDER / f"{config['id']}.json"
    trace = FOLDER / f"{config['id']}.jsonl"
    results = defaultdict(list)
    counter = 0
    began = last_report = monotonic()
    with trace.open("x", encoding="utf-8") as stream:
        while counter < units and monotonic() < stop:
            for label, remaining in cohorts.items():
                if not remaining or monotonic() >= stop:
                    continue
                _, row, menu = remaining.pop(0)
                symbols = OPTION_SYMBOLS[:len(menu)]
                standard = conversation(row, menu, instruction, product, catalog, symbols=symbols)
                messages = {"original": standard, "compact": compact_prompt(standard, row, menu, catalog)}
                order = ("original", "compact") if counter % 2 else ("compact", "original")
                pair = {}
                for name in order:
                    encoded = model.encode(messages[name])
                    scores, seconds = model_scores(model, [encoded], [menu], symbols=symbols)
                    result = top_result(row, menu, scores[0], 0, seconds)
                    pair[name] = choose(result, config["rank_margin_policy"]) | {"tokens": encoded["input_ids"].size(1)}
                results[label].append(pair)
                stream.write(json.dumps({"cohort": label, **pair}, ensure_ascii=False) + "\n")
                stream.flush()
                counter += 1
                if monotonic() - last_report >= 20:
                    last_report = monotonic()
                    update_current(phase=f"Compared original and compact inputs on {counter} paired products",
                                   scores={name: stats(rows) for name, rows in results.items()},
                                   pairs=counter, device=model.device)
    if not counter:
        raise TimeoutError("The prompt comparison did not reach paired inference")
    elapsed = monotonic() - began
    scores = {name: stats(rows) for name, rows in results.items()}
    delta = {name: paired_measures((row["original"], row["compact"]) for row in rows)
             for name, rows in results.items()}
    report = {"scores": scores, "paired": delta, "finished": counter, "planned": units, "seconds": elapsed,
              "paired_products_per_minute": 60 * counter / elapsed,
              "process_peak_rss": getrusage(RUSAGE_SELF).ru_maxrss,
              "diagnostics": {"path": trace.relative_to(ROOT).as_posix(), "sha256": digest(trace)}}
    write_json(output, report)
    update_current(phase=f"Measured complete paired prompts for {counter} product groups", scores=scores,
                   pairs=counter, paired=delta, device=model.device,
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)})


if __name__ == "__main__":
    main()
