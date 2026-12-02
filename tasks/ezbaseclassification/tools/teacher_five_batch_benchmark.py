"""Benchmark training microbatches at the same effective optimizer batch size."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import median
from time import perf_counter

from framework.methodology.state import ROOT, digest, read_json, write_json
from teacher_five_scope import decision
from teacher_wide_numeric import Catalog, load_model, logits
from teacher_wide_order_stability import rotate


def train_batch(model, catalog, ids, trainable, rows, config, microbatch):
    torch = model.torch
    optimizer = torch.optim.AdamW(trainable, lr=config["learning_rate"])
    loss = torch.nn.functional
    effective = config["effective_batch"]
    model.model.train()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    observations = []
    for position in range(0, len(rows), effective):
        group = rows[position:position + effective]
        optimizer.zero_grad(set_to_none=True)
        pressure = []
        for start in range(0, len(group), microbatch):
            current = group[start:start + microbatch]
            targets = torch.tensor([row["target"] for row in current], device=model.device)
            scores, _ = logits(model, current, catalog)
            value = (loss.cross_entropy(scores[:, ids], targets)
                     + 0.18 * loss.cross_entropy(scores, ids[targets]))
            (value * (len(current) / len(group))).backward()
            pressure.append(value.detach() * (len(current) / len(group)))
        torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
        optimizer.step()
        observations.append(sum(pressure))
    torch.cuda.synchronize()
    return {"seconds": perf_counter() - started, "examples": len(rows), "updates": len(observations),
            "loss_by_update": torch.stack(observations).tolist(),
            "peak_gpu_bytes": torch.cuda.max_memory_allocated()}


def validation(model, ids, catalog, rows, seed):
    model.model.eval()
    torch = model.torch
    with torch.inference_mode():
        originals, alternates = [], []
        for arr, destination in ((rows, originals), (rotate(rows, seed), alternates)):
            for start in range(0, len(arr), 2):
                group = arr[start:start + 2]
                scores, _ = logits(model, group, catalog)
                for row, score in zip(group, scores[:, ids].tolist(), strict=True):
                    destination.append((row["paths"], score))
    results = []
    for row, (menu, first), (rotated, other) in zip(rows, originals, alternates, strict=True):
        aligned = dict(zip(rotated, other[1:], strict=True))
        combined = [(first[0]+other[0])/2, *((value+aligned[path])/2
                   for value, path in zip(first[1:], menu, strict=True))]
        choice = decision({**row, "scores": {"combined": combined}})
        results.append({"id": row["id"], "expected": row["expected"], "choice": choice})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = read_json(parser.parse_args().config)
    for name, check in config["inputs"].items():
        if digest(ROOT / name) != check:
            raise ValueError(f"Input changed: {name}")
    session_started = perf_counter()
    catalog = Catalog(ROOT / config["catalog"])
    model, ids = load_model(config)
    torch = model.torch
    base = model.model.get_base_model()
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    trainable = [value for value in model.model.parameters() if value.requires_grad]
    saved = [value.detach().to("cpu", copy=True) for value in trainable]
    training = read_json(ROOT / config["training"])
    evaluation = read_json(ROOT / config["validation"])
    if len(training) % config["effective_batch"]:
        raise ValueError("The matched examples must fill the declared effective batches")
    measures = defaultdict(list)
    for sequence in config["repeats"]:
        for size in sequence:
            with torch.no_grad():
                for parameter, initial in zip(trainable, saved, strict=True):
                    parameter.copy_(initial)
            model.model.zero_grad(set_to_none=True)
            torch.manual_seed(config["seed"])
            observation = train_batch(model, catalog, ids, trainable, training, config, size)
            observation["validation"] = validation(model, ids, catalog, evaluation, config["rotation_seed"])
            measures[size].append(observation)
            print(f"Microbatch {size}: {len(training)} examples in {observation['seconds']:.1f}s", flush=True)
            reference = next(iter(measures[config["repeats"][0][0]]))["validation"]
            output = {}
            for batch, rounds in measures.items():
                elapsed = median(round_result["seconds"] for round_result in rounds)
                output[batch] = {"seconds": elapsed, "examples_per_minute":len(training)*60/elapsed,
                    "peak_gpu_bytes": max(r["peak_gpu_bytes"] for r in rounds),
                    "matching_validation_decisions":sum(r["validation"] == reference for r in rounds),
                    "repeats": rounds}
            write_json(ROOT / config["output"], {"results":output,"training_examples":len(training),
                "validation_examples":len(evaluation), "effective_batch":config["effective_batch"],
                "seconds":perf_counter()-session_started})


if __name__ == "__main__":
    main()
