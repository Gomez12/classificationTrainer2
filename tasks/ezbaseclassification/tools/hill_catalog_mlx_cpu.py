"""Compare the fitted classifier on the local MLX CPU backend."""

import argparse
from collections import Counter
from importlib.metadata import version
import json
import os
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from statistics import median
import sys
from time import monotonic

from baseline import PROMPT, summarize
from breadth_retrieval import normalized_rows
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_catalog_coverage_inventory import source_rows
from hill_evaluate import paired_measures, verify_checkpoint
from hill_mlx import choice_ids, encode, scores
from hill_model import assert_inputs, bounded_stop, conversation, top_result
from hill_rank_margin import choose
from teacher import FOLDER, PROGRESS, RELEASE, TASK, update_current


def merge_lora(weights, adapter, mx):
    settings = read_json(adapter / "adapter_config.json")
    if (settings["peft_type"] != "LORA" or settings["bias"] != "none"
            or any(settings.get(key) for key in ("use_rslora", "use_dora", "use_qalora", "lora_bias", "fan_in_fan_out",
                                                  "modules_to_save", "alpha_pattern", "rank_pattern"))):
        raise ValueError("The CPU port requires a standard unmodified LoRA merge")
    updates = mx.load(str(adapter / "adapter_model.safetensors"))
    suffix = ".lora_A.weight"
    keys = {name.removesuffix(suffix) for name in updates if name.endswith(suffix)}
    if not keys or set(updates) != {base + part for base in keys for part in (suffix, ".lora_B.weight")}:
        raise ValueError("The fitted adapter contains an unsupported tensor")
    rank = settings["r"]
    scale = settings["lora_alpha"] / rank
    for name in keys:
        if not name.startswith("base_model.model."):
            raise ValueError("The adapter does not use the approved model parameter namespace")
        base = name.removeprefix("base_model.model.") + ".weight"
        original = weights[base]
        a, b = (updates[name + part].astype(mx.float32) for part in (suffix, ".lora_B.weight"))
        if len(original.shape) != 2 or a.shape != (rank, original.shape[1]) or b.shape != (original.shape[0], rank):
            raise ValueError("Adapter tensor dimensions differ from the verified base weights")
        weights[base] = original.astype(mx.float32) + scale * (b @ a)
    return len(keys)


def load_cpu(progress, config):
    environment = (ROOT / config["mlx_environment"]).resolve()
    allowed = ROOT / ".artifacts/ezbaseclassification"
    if not environment.is_relative_to(allowed):
        raise ValueError("MLX runtime must come from the local artifact store")
    port = read_json(ROOT / config["upstream_port"])
    if digest(environment / "mlx_lm/models/lfm3.py") != port["sha256"]:
        raise ValueError("The reviewed model operator port differs")
    os.environ.setdefault("VECLIB_MAXIMUM_THREADS", str(config["cpu_threads"]))
    sys.path[:0] = [str(environment), str(RELEASE)]
    for dependency, release in config["mlx_versions"].items():
        if version(dependency) != release:
            raise ValueError(f"Unexpected version of {dependency}")

    import mlx.core as mx
    from mlx_lm.models.lfm3 import Model, ModelArgs
    from runtime.semantic import verify_local
    from transformers import AutoTokenizer

    mx.set_default_device(mx.cpu)
    reference = progress["model"]
    checkpoint = ROOT / reference["download_path"]
    verify_local(checkpoint, reference)
    adapter = verify_checkpoint(config["adapter"])
    core = Model(ModelArgs.from_dict(read_json(checkpoint / "config.json")))
    weights = core.sanitize(mx.load(str(checkpoint / "model.safetensors")))
    count = merge_lora(weights, adapter, mx)
    dtype = {"float16": mx.float16, "float32": mx.float32}[config["dtype"]]
    core.load_weights([(name, value.astype(dtype)) for name, value in weights.items()], strict=True)
    mx.eval(core.parameters())
    core.eval()
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    return core, mx, tokenizer, count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    progress = read_json(PROGRESS)
    stop = bounded_stop(started, config, progress, reserve=35)
    cases = list(normalized_rows(config["panel"]))
    reference = {row["id"]: row for row in source_rows(config["reference"])}
    if {row["id"] for row in cases} != reference.keys():
        raise ValueError("The backend comparison choices do not match the frozen evidence")
    core, mx, tokenizer, merged = load_cpu(progress, config)
    sys.path.insert(0, str(TASK / "deliverables"))
    from agenttrained.runtime.catalog_locale import CatalogChoiceLocale
    from runtime.catalog import Catalog
    from runtime.ingest import Product

    catalog = Catalog(ROOT / config["current_catalog"])
    locales = CatalogChoiceLocale(catalog)
    indices = mx.array(choice_ids(tokenizer))
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    instruction = PROMPT.read_text()
    prepared = []
    for row in cases:
        before = reference[row["id"]]
        menu = row["menu"]
        locale = row["language"]
        if locale == "und" and locales.match(row["evidence"]) == config["typed_choice_locale"]:
            locale = config["typed_choice_locale"]
        if (not menu or before["choice_locale"] != locale
                or any(row[key] != before[key] for key in ("group", "expected", "menu", "language", "format"))):
            raise ValueError("The archived reference did not receive the same inputs")
        messages = conversation({**row, "language": locale}, menu, instruction, Product, catalog,
                                unknown_choice_locales=config["unknown_choice_locales"])
        prepared.append((row, before, encode(tokenizer, messages)))
    initialization = monotonic() - started
    trace = FOLDER / f"{config['id']}.jsonl"
    pairs = []
    counts = Counter()
    with trace.open("x", encoding="utf-8") as out:
        for row, before, tokens in prepared:
            if monotonic() >= stop:
                break
            values, elapsed = scores(core, mx, [tokens], indices, pad)
            candidate = choose(top_result(row, row["menu"], values[0], 0, elapsed), config["rank_margins"])
            pairs.append((before, candidate))
            counts["equal decision"] += before["prediction"] == candidate["prediction"]
            counts["equal winner"] += before["answer"] == candidate["answer"]
            out.write(json.dumps({"reference": before, "candidate": candidate}, ensure_ascii=False) + "\n")
            out.flush()
            if len(pairs) % 15 == 0:
                update_current(phase=f"Compared {len(pairs)} matched MLX CPU decisions", hill_metrics=dict(counts),
                               device="mlx-cpu")
    if not pairs:
        raise TimeoutError("No local CPU backend comparison completed")
    first = summarize(row for row, _ in pairs)
    second = summarize(row for _, row in pairs)
    metrics = {**counts, "records": len(pairs), "planned": len(prepared), "merged_projections": merged,
               "initialization_seconds": initialization, "peak_rss_bytes": getrusage(RUSAGE_SELF).ru_maxrss,
               "archived_reference_seconds": sum(a["seconds"] for a, _ in pairs),
               "mlx_cpu_seconds": sum(b["seconds"] for _, b in pairs),
               "median_paired_speedup": median(a["seconds"] / b["seconds"] for a, b in pairs),
               "maximum_logit_delta": max(abs(a["scores"][key] - b["scores"][key])
                                          for a, b in pairs for key in b["scores"])}
    descriptor = {"path": trace.relative_to(ROOT).as_posix(), "sha256": digest(trace)}
    receipt = FOLDER / f"{config['id']}.json"
    write_json(receipt, {**metrics, "baseline": first, "challenger": second, "paired": paired_measures(pairs),
                         "trace": descriptor, "seconds": monotonic() - started})
    update_current(phase=f"Compared {len(pairs)} fitted model decisions on the MLX CPU backend",
                   scores={"MLX CPU parity": {"baseline": first, "challenger": second}}, hill_metrics=metrics,
                   provenance={"path": receipt.relative_to(ROOT).as_posix(), "sha256": digest(receipt)}, device="mlx-cpu")


if __name__ == "__main__":
    main()
