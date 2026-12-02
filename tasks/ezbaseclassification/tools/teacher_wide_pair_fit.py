"""Fine-tune equivalent 200-candidate orders to agree on catalog path scores."""

import argparse
from collections import Counter
from datetime import datetime, timezone
from math import log
from pathlib import Path
from statistics import fmean
from time import perf_counter

from framework.methodology.state import ROOT, digest, read_json, write_json
from teacher_wide_numeric import Catalog, WIDTH, load_model, logits
from teacher_wide_order_stability import rotate


def variants(rows, seed):
    reorders = rotate(rows, seed)
    for original, alternate in zip(rows, reorders, strict=True):
        lookup = {path: index for index, path in enumerate(alternate["paths"], 1)}
        permutation = [0, *(lookup[path] for path in original["paths"])]
        alternate["target"] = permutation[original["target"]]
        if original["target"] and original["paths"][original["target"] - 1] != original["source_leaf"]:
            raise ValueError("The supervised target does not match its catalog path")
        yield alternate, permutation


def order_loss(torch, left, right, temperature):
    functional = torch.nn.functional
    left = functional.log_softmax(left / temperature, dim=1)
    right = functional.log_softmax(right / temperature, dim=1)
    mixture = torch.logaddexp(left, right) - log(2)
    return temperature**2 * (
        functional.kl_div(mixture, left, reduction="batchmean", log_target=True)
        + functional.kl_div(mixture, right, reduction="batchmean", log_target=True)
    ) / 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = read_json(parser.parse_args().config)
    for name, checksum in config["inputs"].items():
        if digest(ROOT / name) != checksum:
            raise ValueError(f"Experiment input changed: {name}")
    if config["width"] != WIDTH or config["mode"] != "fit":
        raise ValueError("Expected a 200-candidate training configuration")
    started = perf_counter()
    catalog = Catalog(ROOT / config["catalog"])
    model, ids = load_model(config)
    torch = model.torch
    functional = torch.nn.functional
    torch.manual_seed(config["seed"])
    model.model.get_base_model().gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    params = [parameter for parameter in model.model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=config["learning_rate"])
    model.model.train()

    rows = read_json(ROOT / config["training"])
    reorders, permutations = zip(*variants(rows, config["rotation_seed"]), strict=True)
    output = ROOT / config["output"]
    stop = datetime.fromisoformat(config["stop_at"])
    updates, tokens = 0, 0
    seen, losses, consistencies, checkpoints = [], [], [], []

    def checkpoint():
        folder = output.with_name(f"{output.stem}-step-{updates:04d}")
        model.model.save_pretrained(folder, selected_adapters=["reference"])
        folder /= "reference"
        torch.save(optimizer.state_dict(), folder / "optimizer.pt")
        checkpoints.append({"steps": updates, "examples": len(seen), "path": folder.relative_to(ROOT).as_posix(),
                            "files": {file.name: digest(file) for file in sorted(folder.iterdir()) if file.is_file()}})
        write_json(output, {"model": config["models"][0]["id"], "width": WIDTH, "checkpoints": checkpoints,
                            "updates": updates, "examples": len(seen), "scored_views": 2 * len(seen),
                            "independent_groups": len({row["family"] for row in seen}),
                            "branches": len({row["family"].split("/")[0] for row in seen}),
                            "languages": Counter(row["language"] for row in seen),
                            "origins": Counter(row["origin"] for row in seen),
                            "review_rows": sum(row["target"] == 0 for row in seen),
                            "maximum_prompt_tokens": tokens, "seconds": perf_counter() - started,
                            "peak_gpu_bytes": torch.cuda.max_memory_allocated(),
                            "loss_first": fmean(losses[:8]), "loss_recent": fmean(losses[-8:]),
                            "consistency_first": fmean(consistencies[:8]),
                            "consistency_recent": fmean(consistencies[-8:])})
        print(f"Checkpoint {updates} with {len(seen)} groups and {2 * len(seen)} paired views", flush=True)

    size = config["batch_size"]
    for start in range(0, len(rows), size):
        if datetime.now(timezone.utc) >= stop or updates >= config["max_steps"]:
            break
        originals = rows[start:start + size]
        alternates = reorders[start:start + size]
        batch = [*originals, *alternates]
        expected = torch.tensor([row["target"] for row in batch], device=model.device)
        alignment = torch.tensor(permutations[start:start + size], device=model.device)
        optimizer.zero_grad(set_to_none=True)
        full, length = logits(model, batch, catalog)
        numeric = full[:, ids]
        left, right = numeric.split(len(originals), dim=0)
        consistency = order_loss(torch, left, right.gather(1, alignment), config["temperature"])
        supervised = (functional.cross_entropy(numeric, expected)
                      + 0.14 * functional.cross_entropy(full, ids[expected]))
        loss = supervised + config["consistency_weight"] * consistency
        if not torch.isfinite(loss):
            raise ArithmeticError("Non-finite loss while aligning candidate orders")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        updates += 1
        seen.extend(originals)
        tokens = max(tokens, length)
        losses.append(float(loss.detach()))
        consistencies.append(float(consistency.detach()))
        if updates in config["checkpoint_steps"]:
            checkpoint()
    if updates and (not checkpoints or checkpoints[-1]["steps"] != updates):
        checkpoint()
    if not checkpoints:
        raise TimeoutError("No CUDA update completed")


if __name__ == "__main__":
    main()
