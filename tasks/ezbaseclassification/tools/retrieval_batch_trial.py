"""Test whether batching preserves model decisions and speeds the scaled development benchmark."""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
from hashlib import sha256
import gzip
import json
from pathlib import Path
import sys
from time import perf_counter

from baseline import LETTERS, PROMPT, prompt
from framework.methodology.state import ROOT, digest, read_json, write_json
from retrieval_scale_trial import panel_rows
from teacher import CATALOG, FOLDER, PROGRESS, RELEASE, update_current


def run_batch(model, encoded):
    torch = model.torch
    lengths = [item["input_ids"].size(1) for item in encoded]
    pad = model.tokenizer.pad_token_id
    if pad is None:
        pad = model.tokenizer.eos_token_id
    tokens = torch.full((len(encoded), max(lengths)), pad, dtype=torch.long, device=model.device)
    attention = torch.zeros_like(tokens)
    for row, size in enumerate(lengths):
        tokens[row, :size] = encoded[row]["input_ids"][0]
        attention[row, :size] = encoded[row]["attention_mask"][0]
    plain = model.model
    hidden = plain.model(input_ids=tokens, attention_mask=attention, use_cache=False).last_hidden_state
    ends = torch.tensor(lengths, device=model.device) - 1
    return plain.lm_head(hidden[torch.arange(len(encoded), device=model.device), ends])


def outcome(model, logits, menu, threshold):
    letters = LETTERS[:len(menu)] + "X"
    values = [float(logits[model.tokens[letter]].max()) for letter in letters]
    order = sorted(range(len(values)), key=lambda i: -values[i])
    lead = values[order[0]] - values[order[1]]
    prediction = menu[order[0]] if order[0] < len(menu) and lead >= threshold else None
    return prediction, letters[order[0]], lead


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    config = read_json(parser.parse_args().config)
    progress = read_json(PROGRESS)
    deadline = datetime.fromisoformat(progress["deadline"])
    available = lambda: (deadline - datetime.now(timezone.utc)).total_seconds()
    for path, checksum in config["inputs"].items():
        if digest(ROOT / path) != checksum:
            raise ValueError(f"Pilot input changed: {path}")
    manifest = read_json(ROOT / config["panel"])
    target = read_json(ROOT / config["retrieval"])
    trace = target["traces"]["catalog_synthetic"]
    trace_path = ROOT / trace["path"]
    if digest(trace_path) != trace["sha256"]:
        raise ValueError("The measured shortlist trace changed")
    with gzip.open(trace_path, "rt", encoding="utf-8") as stream:
        menus = {}
        for line in stream:
            row = json.loads(line)
            menus[row["key"]] = row[config["retrieval_policy"]]
    by_language = defaultdict(list)
    for record in panel_rows(manifest):
        if len(menus.get(record["id"], [])) == 8:
            by_language[record["language"]].append(record)
    picks = []
    used = set()
    for rows in by_language.values():
        rows.sort(key=lambda row: sha256(f"{config['seed']}|{row['id']}".encode()).digest())
        chosen = 0
        for case in rows:
            if case["group"] not in used:
                picks.append(case)
                used.add(case["group"])
                chosen += 1
                if chosen == config["per_language"]:
                    break
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog
    from runtime.ingest import Product
    from runtime.semantic import SemanticModel

    catalog = Catalog(CATALOG)
    instruction = PROMPT.read_text()
    reference = progress["model"]
    update_current(phase="Loading the pinned model for the batched inference comparison")
    model = SemanticModel(ROOT / reference["download_path"], reference)
    torch = model.torch
    cases = [(item, menus[item["id"]], model.encode(prompt(
        Product("synthetic", item["id"], item["id"], None, item["evidence"], item["language"]),
        catalog, menus[item["id"]], instruction))) for item in picks]
    comparisons = []
    one_seconds = []
    batch_seconds = []
    width = len(by_language)
    for offset in range(0, len(cases), width):
        if available() < 35:
            break
        cohort = cases[offset:offset + width]
        with torch.inference_mode():
            before = perf_counter()
            batch = run_batch(model, [data for _, _, data in cohort])
            batch = [outcome(model, logits, menu, config["threshold"]) for logits, (_, menu, _) in zip(batch, cohort)]
            batch_elapsed = perf_counter() - before
            singles = []
            single_elapsed = 0
            for _, menu, data in cohort:
                if available() < 15:
                    break
                started = perf_counter()
                logits = model.model(**data, logits_to_keep=1, use_cache=False).logits[0, -1]
                singles.append(outcome(model, logits, menu, config["threshold"]))
                single_elapsed += perf_counter() - started
        if len(singles) != len(cohort):
            break
        one_seconds.append(single_elapsed)
        batch_seconds.append(batch_elapsed)
        for (item, _, _), sequential, bundled in zip(cohort, singles, batch, strict=True):
            comparisons.append({"id": item["id"], "group": item["group"], "expected": item["expected"],
                                "single": sequential, "batch": bundled})
        update_current(phase=f"Checked batched inference against {len(comparisons)} sequential model decisions")
    results = {
        "scope": "model_inference_throughput_pilot", "device": model.device, "records": len(comparisons),
        "target": len(cases), "batch_width": width,
        "matching_status_and_leaf": sum(row["single"][0] == row["batch"][0] for row in comparisons),
        "matching_top_option": sum(row["single"][1] == row["batch"][1] for row in comparisons),
        "maximum_margin_drift": max((abs(row["single"][2] - row["batch"][2]) for row in comparisons), default=None),
        "sequential_seconds": sum(one_seconds), "batch_seconds": sum(batch_seconds),
        "sequential_correct": sum(row["single"][0] == row["expected"] for row in comparisons),
        "batch_correct": sum(row["batch"][0] == row["expected"] for row in comparisons),
        "details": comparisons,
    }
    write_json(FOLDER / "scale-batch-result.json", results)
    update_current(batch_pilot={key: value for key, value in results.items() if key != "details"},
                   phase="Saved the matched model inference pilot", device=model.device)


if __name__ == "__main__":
    main()
