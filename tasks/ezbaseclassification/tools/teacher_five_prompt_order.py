"""Compare article placement in the unchanged 200-choice numeric prompt."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import fmean
from time import perf_counter

from framework.methodology.state import ROOT, digest, read_json, write_json
from teacher_five_scope import decision
from teacher_wide_calibration import assess
from teacher_wide_numeric import Catalog, WIDTH, load_model, numeric_prompt
from teacher_wide_order_stability import pair, rotate


SEPARATOR = "\nCatalog paths\n"


def conversation(catalog, row, layout):
    messages = numeric_prompt(catalog, row["evidence"], row["language"], row["paths"])
    if layout == "reference":
        return messages
    quoted, sep, paths = messages[-1]["content"].partition(SEPARATOR)
    if not sep or not quoted.startswith("Article\n"):
        raise ValueError("An unexpected reference prompt structure was supplied")
    if layout == "article-last":
        text = "Catalog paths\n" + paths + "\n" + quoted
    elif layout == "repeated-article":
        text = messages[-1]["content"] + "\n" + quoted
    else:
        raise ValueError(f"Unknown prompt layout: {layout}")
    return [messages[0], {**messages[-1], "content": text}]


def score(model, ids, messages):
    torch = model.torch
    encoded = model.encode(messages)
    tokens = encoded["input_ids"].shape[1]
    base = model.model.get_base_model()
    with torch.inference_mode():
        features = base.model(input_ids=encoded["input_ids"], attention_mask=encoded["attention_mask"],
                              use_cache=False).last_hidden_state[:, -1]
        values = base.lm_head(features).float()[0, ids]
    if not torch.isfinite(values).all():
        raise ArithmeticError("Non-finite numeric choices")
    return values.tolist(), tokens


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = read_json(parser.parse_args().config)
    for name, checksum in config["inputs"].items():
        if digest(ROOT / name) != checksum:
            raise ValueError(f"Input changed: {name}")
    started = perf_counter()
    catalog = Catalog(ROOT / config["catalog"])
    model, ids = load_model(config)
    model.model.eval()
    output = ROOT / config["directory"]
    board, raw, total = {}, {}, 0
    for name, filename in config["panels"].items():
        rows = read_json(ROOT / filename)
        layouts = config["layouts"]
        measurements = defaultdict(list)
        count_tokens = defaultdict(list)
        seconds = defaultdict(float)
        for order, sample in (("original", rows), ("alternate", rotate(rows, config["rotation_seed"]))):
            scored = []
            for row in sample:
                scores = {}
                for layout in layouts:
                    initial = perf_counter()
                    predictions, length = score(model, ids, conversation(catalog, row, layout))
                    seconds[layout] += perf_counter() - initial
                    scores[layout] = predictions
                    count_tokens[layout].append(length)
                scored.append({key: row[key] for key in ("id", "expected", "paths")} | {"scores": scores})
            raw[f"{name}-{order}"] = scored
        aligned = {layout: pair(raw[f"{name}-original"], raw[f"{name}-alternate"], layout, 0.5) for layout in layouts}
        for layout, items in aligned.items():
            for original, changed in zip(aligned["reference"], items, strict=True):
                before, after = decision(original), decision(changed)
                if before != after:
                    measurements[layout].append({"id": changed["id"], "expected": changed["expected"],
                                                 "baseline": before, "challenger": after})
        board[name] = {layout: {"metrics": assess(items, "combined", (0., 0.5, 1.5)),
                                "mean_prompt_tokens": fmean(count_tokens[layout]),
                                "mean_forward_seconds": seconds[layout] / len(count_tokens[layout]),
                                "changes": measurements[layout]} for layout, items in aligned.items()}
        total += len(rows)
    elapsed = perf_counter() - started
    payload = output / "scores.json"
    write_json(payload, raw)
    write_json(output / "results.json", {"width": WIDTH, "paired_cases": total, "panels": board,
        "seconds": elapsed, "paired_cases_per_minute": total * 60 / elapsed,
        "peak_gpu_bytes": model.torch.cuda.max_memory_allocated(), "scores_sha256": digest(payload)})


if __name__ == "__main__":
    main()
