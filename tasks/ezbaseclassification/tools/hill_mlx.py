"""Benchmark an isolated MLX backend using the same local LFM3 weights and model choices."""

import argparse
from collections import Counter
import json
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from statistics import median
import sys
from time import monotonic

from baseline import LETTERS, PROMPT
from breadth_retrieval import normalized_rows
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_evaluate import paired_measures
from hill_model import assert_inputs, bounded_stop, breakdown, conversation, top_result
from teacher import CATALOG, FOLDER, PROGRESS, RELEASE, update_current


def load_mlx(progress, config):
    environment = (ROOT / config["mlx_environment"]).resolve()
    if not environment.is_relative_to(ROOT / ".artifacts/ezbaseclassification"):
        raise ValueError("MLX runtime must come from the isolated local artifact store")
    exported = read_json(ROOT / config["upstream_port"])
    if digest(environment / "mlx_lm/models/lfm3.py") != exported["sha256"]:
        raise ValueError("The reviewed LFM3 operator port differs")
    sys.path[:0] = [str(environment), str(RELEASE)]
    from importlib.metadata import version
    for package, release in config["mlx_versions"].items():
        if version(package) != release:
            raise ValueError(f"Unexpected MLX dependency version: {package}")

    import mlx.core as mx
    from mlx_lm.models.lfm3 import Model, ModelArgs
    from runtime.catalog import Catalog
    from runtime.ingest import Product
    from runtime.semantic import verify_local
    from transformers import AutoTokenizer

    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        raise RuntimeError("The isolated MLX operator setup requires Metal")
    reference = progress["model"]
    checkpoint = ROOT / reference["download_path"]
    verify_local(checkpoint, reference)
    weights = mx.load(str(checkpoint / "model.safetensors"))
    architecture = read_json(checkpoint / "config.json")
    core = Model(ModelArgs.from_dict(architecture))
    dtype = {"float16": mx.float16, "bfloat16": mx.bfloat16}[config["dtype"]]
    core.load_weights([(name, value.astype(dtype)) for name, value in core.sanitize(weights).items()], strict=True)
    mx.eval(core.parameters())
    core.eval()
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    return Catalog(CATALOG), Product, core, mx, tokenizer


def choice_ids(tokenizer):
    values = []
    for symbol in LETTERS + "X":
        tokens = [tokenizer.encode(text, add_special_tokens=False) for text in (symbol, f" {symbol}", f"\n{symbol}")]
        ids = list(dict.fromkeys(seq[0] for seq in tokens if len(seq) == 1))
        if not ids:
            raise ValueError(f"No single-token option encoding for {symbol}")
        values.append(ids)
    width = max(map(len, values))
    return [ids + ids[:1] * (width - len(ids)) for ids in values]


def encode(tokenizer, messages):
    output = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                           enable_thinking=False, return_dict=True)
    return output["input_ids"]


def terminal_hidden(core, mx, token_ids, pad_id):
    lengths = [len(ids) for ids in token_ids]
    width = max(lengths)
    tokens = mx.array([ids + [pad_id] * (width - length) for ids, length in zip(token_ids, lengths)])
    hidden = core.model(tokens)
    return hidden[mx.arange(len(lengths)), mx.array(lengths) - 1]


def scores(core, mx, ids, options, pad_id):
    started = monotonic()
    terminal = terminal_hidden(core, mx, ids, pad_id)
    if core.args.tie_word_embeddings:
        weights = core.model.embed_tokens.weight
    else:
        weights = core.lm_head.weight
    values = mx.matmul(terminal, weights[options.flatten()].T).reshape(
        len(ids), len(LETTERS) + 1, options.shape[-1]).max(axis=-1)
    answers = [dict(zip(LETTERS + "X", record)) for record in values.tolist()]
    return answers, monotonic() - started


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    entry = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    progress = read_json(PROGRESS)
    stop = bounded_stop(entry, config, progress, reserve=35)
    source = {row["id"]: row for row in normalized_rows(config["panel"])}
    baseline = ROOT / config["baseline"]["path"]
    if digest(baseline) != config["baseline"]["sha256"]:
        raise ValueError("The frozen original backend baseline differs")
    with baseline.open(encoding="utf-8") as handle:
        cases = [(source[row["id"]], row) for row in map(json.loads, handle)]
    update_current(phase=f"Loading the same checkpoint via isolated MLX for {len(cases)} measured comparisons")
    catalog, product_type, core, mx, tokenizer = load_mlx(progress, config)
    letters = mx.array(choice_ids(tokenizer))
    instruction = PROMPT.read_text()
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    prepared = [(row, baseline, encode(tokenizer, conversation(
        row, baseline["menu"], instruction, product_type, catalog))) for row, baseline in cases]
    scores(core, mx, [prepared[0][2]], letters, pad)
    width = config["batch_size"]
    scores(core, mx, [row[2] for row in prepared[:width]], letters, pad)
    cold = monotonic() - entry
    started = monotonic()
    paired = []
    rates = []
    exact_deltas = []
    counts = Counter()
    path = FOLDER / f"{config['id']}.jsonl"
    threshold = config["threshold"]
    with path.open("x", encoding="utf-8") as stream:
        for offset in range(0, len(prepared), width):
            if monotonic() >= stop:
                break
            cohort = prepared[offset:offset + width]
            batch, elapsed = scores(core, mx, [row[2] for row in cohort], letters, pad)
            rates.append(elapsed)
            compare_single = offset < width * config["single_comparison_batches"]
            for (row, baseline, tokenized), values in zip(cohort, batch):
                alternate = top_result(row, baseline["menu"], values, threshold, elapsed / len(cohort))
                if compare_single:
                    one, seconds = scores(core, mx, [tokenized], letters, pad)
                    single = top_result(row, baseline["menu"], one[0], threshold, seconds)
                    counts["single_and_batch_equal"] += single["prediction"] == alternate["prediction"]
                    counts["single_batch_pairs"] += 1
                counts["backend_equal_leaf_or_abstention"] += baseline["prediction"] == alternate["prediction"]
                counts["backend_equal_best_symbol"] += baseline["answer"] == alternate["answer"]
                exact_deltas.extend(abs(values[choice] - baseline["scores"][choice]) for choice in values)
                paired.append((baseline, alternate))
                stream.write(json.dumps({"torch_mps": baseline, "mlx_metal": alternate},
                                        ensure_ascii=False) + "\n")
            stream.flush()
            if not offset or (offset // width) % 8 == 0:
                update_current(phase=f"Measured {len(paired)} identical prompts on both local GPU backends",
                               hill_metrics={**counts, "paired_products": len(paired)}, device="mlx-metal")
    if not paired:
        raise RuntimeError("No MLX model prediction completed")
    methods = {arm: breakdown([row[i] for row in paired]) for i, arm in enumerate(("Torch MPS", "MLX Metal"))}
    descriptor = {"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)}
    metrics = {**counts, "records": len(paired), "mlx_batches": len(rates), "model_startup_seconds": cold,
               "batch_size": width, "median_absolute_logit_difference": median(exact_deltas),
               "maximum_absolute_logit_difference": max(exact_deltas),
               "torch_measured_forward_seconds": sum(row[0]["seconds"] for row in paired),
               "mlx_measured_forward_seconds": sum(rates),
               "mlx_paired_cases_per_minute": len(paired) * 60 / (monotonic() - started),
               "rss_bytes": getrusage(RUSAGE_SELF).ru_maxrss}
    summary = {"methods": methods, "metrics": metrics, "paired": paired_measures(paired),
               "trace": descriptor, "dtype": config["dtype"], "model_revision": progress["model"]["revision"]}
    write_json(FOLDER / f"{config['id']}.json", summary)
    update_current(phase=f"Completed backend qualification for {len(paired)} product families",
                   scores={"Golden Synthetic development · backend comparison": {
                       name: aggregate["all"] for name, aggregate in methods.items()}},
                   hill_metrics=metrics, diagnostics=descriptor, paired=summary["paired"], device="mlx-metal")


if __name__ == "__main__":
    main()
