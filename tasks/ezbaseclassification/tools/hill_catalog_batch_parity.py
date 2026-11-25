"""Verify grouped exact-option inference against already recorded single forwards."""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median
import sys
from time import monotonic

from baseline import LETTERS, PROMPT, summarize
from breadth_retrieval import normalized_rows
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_evaluate import verify_checkpoint
from hill_model import (assert_inputs, bounded_stop, conversation, load_components, model_scores, option_token_ids,
                        top_result)
from hill_rank_margin import choose
from teacher import FOLDER, PROGRESS, RELEASE, update_current


def grouped_scores(model, encoded, symbols=LETTERS):
    torch = model.torch
    core = model.model.get_base_model() if hasattr(model.model, "get_base_model") else model.model
    pad = model.tokenizer.pad_token_id
    if pad is None:
        pad = model.tokenizer.eos_token_id
    lengths = [item["input_ids"].size(1) for item in encoded]
    tokens = torch.full((len(lengths), max(lengths)), pad, dtype=torch.long, device=model.device)
    masks = torch.zeros_like(tokens)
    for index, (size, values) in enumerate(zip(lengths, encoded, strict=True)):
        tokens[index, :size] = values["input_ids"][0]
        masks[index, :size] = values["attention_mask"][0]
    choices = symbols + "X"
    ids = option_token_ids(model, choices)
    width = max(map(len, ids))
    indices = torch.tensor([value + value[:1] * (width - len(value)) for value in ids], device=model.device)
    started = monotonic()
    with torch.inference_mode():
        hidden = core.model(input_ids=tokens, attention_mask=masks, use_cache=False).last_hidden_state
        last = torch.tensor(lengths, dtype=torch.long, device=model.device) - 1
        logits = core.lm_head(hidden[torch.arange(len(lengths), device=model.device), last])
        values = logits[:, indices.flatten()].reshape(-1, len(choices), width).amax(-1).tolist()
    return [dict(zip(choices, value)) for value in values], monotonic() - started


def needs_single(row, margins, epsilon):
    if row["answer"] == "X":
        boundary = min(margins.values())
        return row["gap"] < epsilon or abs(row["gap"] - boundary) < epsilon
    threshold = margins["first"] if row["answer"] == "A" else margins["later"]
    return abs(row["gap"] - threshold) <= epsilon


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    progress = read_json(PROGRESS)
    stop = bounded_stop(started, config, progress, reserve=30)
    checkpoint = verify_checkpoint(config["adapter"])
    baseline_path = ROOT / config["recorded"]["path"]
    if digest(baseline_path) != config["recorded"]["sha256"]:
        raise ValueError("The previous single-forward trace has changed")
    with baseline_path.open(encoding="utf-8") as stream:
        reference = [row for row in map(json.loads, stream) if row["menu"]]
    selected = reference[:config["records"]]
    source = {row["id"]: row for row in normalized_rows(config["plan"])}
    _, product_type, model = load_components(progress, adapter=checkpoint.as_posix())
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog

    catalog = Catalog(ROOT / config["current_catalog"])
    inst = PROMPT.read_text()
    prepared = []
    for baseline in selected:
        row = source[baseline["id"]]
        if row["menu"] != baseline["menu"] or row["expected"] != baseline["expected"]:
            raise ValueError("Grouped replay choice or class differs from the frozen case")
        encoded = model.encode(conversation(row, row["menu"], inst, product_type, catalog,
                                           unknown_choice_locales=config["unknown_choice_locales"]))
        prepared.append((baseline, row, encoded))
    stats = Counter()
    deltas, differing, before, after = [], [], [], []
    group_seconds, replay_seconds = 0.0, 0.0
    report_time = monotonic()
    output = FOLDER / f"{config['id']}.jsonl"
    width = config["batch_width"]
    with output.open("x", encoding="utf-8") as trace:
        for start in range(0, len(prepared), width):
            if monotonic() >= stop:
                break
            batch = prepared[start:start + width]
            scores, elapsed = grouped_scores(model, [entry[2] for entry in batch])
            group_seconds += elapsed
            for (old, row, encoded), values in zip(batch, scores, strict=True):
                changed = top_result(row, row["menu"], values, 0, elapsed / len(batch))
                changed = choose(changed, config["rank_margins"])
                preserved = changed["prediction"] == old["prediction"]
                retried = needs_single(changed, config["rank_margins"], config["margin_guard"])
                fallback = changed
                if retried:
                    one, duration = model_scores(model, [encoded], [row["menu"]])
                    fallback = choose(top_result(row, row["menu"], one[0], 0, duration), config["rank_margins"])
                    replay_seconds += duration
                preserved_with_guard = fallback["prediction"] == old["prediction"]
                stats.update({"pairs": 1, "same raw decision": preserved, "guarded decision matches": preserved_with_guard,
                              "same winner": changed["answer"] == old["answer"], "single guard activated": retried})
                deltas.extend(abs(old["scores"][symbol] - values[symbol]) for symbol in values)
                if not preserved:
                    differing.append({"id": old["id"], "old": old["prediction"], "new": changed["prediction"],
                                      "old_winner": old["answer"], "new_winner": changed["answer"],
                                      "old_margin": old["gap"], "new_margin": changed["gap"], "single_guard": retried})
                before.append(old)
                after.append(fallback)
                trace.write(json.dumps({"id": old["id"], "single": old["prediction"],
                                        "grouped": changed["prediction"], "guarded": fallback["prediction"]}) + "\n")
            if monotonic() - report_time >= 30:
                report_time = monotonic()
                update_current(phase=f"Checked decision parity on {len(after):,} matched catalog cases",
                               hill_metrics=dict(stats), device=model.device)
    if not before:
        raise TimeoutError("The grouped parity check could not compare a case")
    receipt = FOLDER / f"{config['id']}.json"
    report = {"reference": config["recorded"], "batch_width": width, "margin_guard": config["margin_guard"],
              "counts": stats, "single": summarize(before), "guarded": summarize(after),
              "median_absolute_logit_delta": median(deltas), "max_absolute_logit_delta": max(deltas),
              "recorded_single_forward_seconds": sum(row["seconds"] for row in before),
              "grouped_forward_seconds": group_seconds, "individual_guard_forward_seconds": replay_seconds,
              "differences": differing[:30], "trace": {"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)},
              "seconds": monotonic() - started}
    write_json(receipt, report)
    update_current(phase=f"Completed matched single and grouped decisions on {len(after):,} cases",
                   hill_metrics=dict(stats), provenance={"path": receipt.relative_to(ROOT).as_posix(),
                                                         "sha256": digest(receipt)}, device=model.device)


if __name__ == "__main__":
    main()
