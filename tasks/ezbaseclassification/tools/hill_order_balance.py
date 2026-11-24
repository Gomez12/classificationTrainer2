"""Isolate option-order effects using the same article, choices and model weights."""

import argparse
from collections import Counter
import json
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from statistics import fmean
from time import monotonic

from baseline import PROMPT, summarize
from breadth_retrieval import normalized_rows
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_evaluate import paired_measures, verify_checkpoint, verify_panel_exposure
from hill_model import OPTION_SYMBOLS, assert_inputs, bounded_stop, conversation, load_components, model_scores, top_result
from hill_rank_margin import choose, load_arm
from teacher import FOLDER, PROGRESS, update_current


def aligned_scores(original, swapped, positions):
    x = fmean((original["X"], swapped["X"]))
    result = {forward: fmean((original[forward], swapped[backward])) for forward, backward in positions}
    return result | {"X": x}


def compare(source, previous, reverse_scores, reverse_seconds, policy):
    menu = previous["menu"]
    if not menu:
        return previous, previous, previous
    symbols = OPTION_SYMBOLS[:len(menu)]
    positions = tuple(zip(symbols, reversed(symbols)))
    restored = {forward: reverse_scores[backward] for forward, backward in positions} | {"X": reverse_scores["X"]}
    averaged = aligned_scores(previous["scores"], reverse_scores, positions)
    swapped = choose(top_result(source, menu, restored, 0, reverse_seconds), policy)
    mean = choose(top_result(source, menu, averaged, 0, previous["seconds"] + reverse_seconds), policy)
    agreement = {**mean, "prediction": mean["prediction"]
                  if previous["prediction"] == swapped["prediction"] == mean["prediction"] else None}
    return swapped, mean, agreement


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    started = monotonic()
    progress = read_json(PROGRESS)
    stop = bounded_stop(started, config, progress, reserve=25)
    policy = config["rank_margin_policy"]
    source = {row["id"]: row for row in normalized_rows(config["panel"])}
    checkpoint = verify_checkpoint(config["adapter"])
    verify_panel_exposure(source, checkpoint)
    original = load_arm(config["baseline"])
    if any(row["id"] not in source or row["expected"] != source[row["id"]]["expected"] for row in original):
        raise ValueError("The archived baseline predictions do not match the input panel")
    if config.get("take_ids"):
        identities = set(config["take_ids"])
        original = [row for row in original if row["id"] in identities]
        if identities != {row["id"] for row in original}:
            raise ValueError("Some declared articles are absent from the matched trace")
    instruction = PROMPT.read_text()
    update_current(phase=f"Preparing {len(original)} matched order-reversal experiments")
    catalog, product, model = load_components(progress, checkpoint.as_posix())
    trace = FOLDER / f"{config['id']}.jsonl"
    panel = config["panel_label"]
    cases = []
    changes = Counter()
    t0 = last_report = monotonic()
    labels = ("original", "reversed", "mean", "agreement")

    def scores():
        return {name: summarize(row[i] for row in cases) for i, name in enumerate(labels)}

    with trace.open("x", encoding="utf-8") as stream:
        for row in original:
            if monotonic() >= stop:
                break
            sample = source[row["id"]]
            base = choose(row, policy)
            menu = base["menu"]
            if menu:
                shuffled = list(reversed(menu))
                prompt = conversation(sample, shuffled, instruction, product, catalog, symbols=OPTION_SYMBOLS[:len(menu)],
                                      unknown_choice_locales=config.get("unknown_choice_locales", ()))
                result, seconds = model_scores(model, [model.encode(prompt)], [shuffled], symbols=OPTION_SYMBOLS[:len(menu)])
                reverse, mean, agreement = compare(sample, base, result[0], seconds, policy)
            else:
                reverse = mean = agreement = base
            for candidate in (reverse, mean, agreement):
                if "source" in sample:
                    candidate["source"] = sample["source"]
            changes["different_raw_top_after_reverse"] += base["answer"] != reverse["answer"]
            changes["different_issued_after_reverse"] += base["prediction"] != reverse["prediction"]
            cases.append((base, reverse, mean, agreement))
            stream.write(json.dumps(dict(zip(labels, cases[-1])), ensure_ascii=False) + "\n")
            stream.flush()
            if monotonic() - last_report > 20:
                last_report = monotonic()
                update_current(phase=f"Compared option-order sensitivity on {len(cases)} matched products",
                               pairs=len(cases), scores={panel: scores()}, device=model.device)
    if not cases:
        raise TimeoutError("No matched reverse-order scores were produced")
    output = FOLDER / f"{config['id']}.json"
    elapsed = monotonic() - t0
    report = {"scores": scores(), "records": len(cases), "target": len(original),
              "groups": len({row[0]["group"] for row in cases}), "changes": changes,
              "paired": {key: paired_measures((row[0], row[i]) for row in cases)
                         for i, key in enumerate(labels) if i != 0},
              "diagnostics": {"path": trace.relative_to(ROOT).as_posix(), "sha256": digest(trace)},
              "seconds": elapsed, "pairs_per_minute": 60 * len(cases) / elapsed,
              "device": model.device, "peak_process_rss": getrusage(RUSAGE_SELF).ru_maxrss}
    write_json(output, report)
    update_current(phase=f"Recorded counterbalanced model choices for {len(cases)} products",
                   pairs=len(cases), scores={panel: report["scores"]},
                   hill_metrics={"reordered model choices": changes["different_raw_top_after_reverse"]},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device=model.device)


if __name__ == "__main__":
    main()
