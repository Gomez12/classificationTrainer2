"""Fine-tune the numeric route with explicit wrong-path separation."""

import argparse
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from statistics import fmean
from time import perf_counter

from framework.methodology.state import ROOT, digest, read_json, write_json
from teacher_wide_numeric import Catalog, WIDTH, load_model, logits


def validate_rows(rows):
    for row in rows:
        paths = row["paths"]
        target = row["target"]
        sibling = row.get("contrast", 0)
        hard_negative = row.get("hard_negative", 0)
        if len(paths) != WIDTH or len(set(paths)) != WIDTH or not 0 <= target <= WIDTH:
            raise ValueError("Training row has an invalid numeric catalog menu")
        if target and paths[target - 1] != row["source_leaf"]:
            raise ValueError("Training target does not identify the recorded leaf")
        if hard_negative and (sibling or not target or not 1 <= hard_negative <= WIDTH or hard_negative == target):
            raise ValueError("A mined contrast needs one distinct valid catalog selection")
        if sibling:
            if not target or not 1 <= sibling <= WIDTH or sibling == target:
                raise ValueError("A sibling contrast needs two distinct valid catalog selections")
            left = paths[target - 1].rsplit("/", 1)[0]
            right = paths[sibling - 1].rsplit("/", 1)[0]
            if left != right:
                raise ValueError("A sibling contrast changed catalog families")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = read_json(parser.parse_args().config)
    for name, checksum in config["inputs"].items():
        if digest(ROOT / name) != checksum:
            raise ValueError(f"Input changed: {name}")
    started = perf_counter()
    rows = read_json(ROOT / config["training"])
    validate_rows(rows)
    catalog = Catalog(ROOT / config["catalog"])
    model, ids = load_model(config)
    torch = model.torch
    torch.manual_seed(config["seed"])
    model.model.get_base_model().gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.model.train()
    trainable = [parameter for parameter in model.model.parameters() if parameter.requires_grad]
    optim = torch.optim.AdamW(trainable, lr=config["learning_rate"])
    loss_function = torch.nn.functional
    output = ROOT / config["output"]
    bound = datetime.fromisoformat(config["stop_at"])
    seen, losses, separations, checkpoints = [], [], [], []
    updates = 0

    def save():
        directory = output.parent / f"{config['id']}-step-{updates:04d}"
        model.model.save_pretrained(directory, selected_adapters=["reference"])
        directory /= "reference"
        torch.save(optim.state_dict(), directory / "optimizer.pt")
        checkpoint = {"steps": updates, "examples": len(seen), "path": directory.relative_to(ROOT).as_posix(),
                      "files": {file.name: digest(file) for file in sorted(directory.iterdir()) if file.is_file()}}
        checkpoints.append(checkpoint)
        examples = {row["id"]: row for row in seen}
        write_json(output, {"model": config["models"][0]["id"], "width": WIDTH, "checkpoints": checkpoints,
                            "updates": updates, "examples": len(seen), "unique_cases": len(examples),
                            "independent_groups": len({row["family"] for row in examples.values()}),
                            "contrast_groups": len({row["family"] for row in examples.values() if row.get("contrast")}),
                            "hard_negative_groups": len({row["family"] for row in examples.values()
                                                         if row.get("hard_negative")}),
                            "origins": Counter(row["origin"] for row in examples.values()),
                            "languages": Counter(row["language"] for row in examples.values()),
                            "review_rows": sum(not row["target"] for row in seen), "seconds": perf_counter() - started,
                            "peak_gpu_bytes": torch.cuda.max_memory_allocated(), "loss_first": fmean(losses[:8]),
                            "loss_recent": fmean(losses[-8:]), "last_sibling_loss": fmean(separations[-8:])})
        print(f"Checkpoint {updates} after {len(examples)} cases", flush=True)

    size = config["batch_size"]
    for index in range(0, len(rows), size):
        if datetime.now(timezone.utc) >= bound or updates >= config["max_steps"]:
            break
        batch = rows[index:index + size]
        targets = torch.tensor([row["target"] for row in batch], device=model.device)
        negatives = torch.tensor([row.get("contrast", 0) or row.get("hard_negative", 0)
                                  for row in batch], device=model.device)
        selected = torch.arange(len(batch), device=model.device)
        optim.zero_grad(set_to_none=True)
        scores, _ = logits(model, batch, catalog)
        numeric = scores[:, ids]
        mask = negatives > 0
        gap = numeric[selected, targets] - numeric[selected, negatives]
        margin_loss = loss_function.softplus(config["sibling_margin"] - gap[mask]).mean() if mask.any() else gap.new_zeros(())
        loss = (loss_function.cross_entropy(numeric, targets)
                + 0.18 * loss_function.cross_entropy(scores, ids[targets])
                + config["sibling_weight"] * margin_loss)
        if not torch.isfinite(loss):
            raise ArithmeticError("Non-finite sibling fit loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
        optim.step()
        updates += 1
        seen.extend(batch)
        losses.append(float(loss.detach()))
        separations.append(float(margin_loss.detach()))
        if updates in config["checkpoint_steps"]:
            save()
    if updates and (not checkpoints or checkpoints[-1]["steps"] != updates):
        save()
    if not checkpoints:
        raise TimeoutError("No sibling-training update completed")


if __name__ == "__main__":
    main()
