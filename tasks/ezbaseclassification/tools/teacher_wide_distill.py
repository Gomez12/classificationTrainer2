"""Fine-tune a wide numeric adapter with exact targets and reliable reference scores."""

import argparse
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from statistics import fmean
from time import perf_counter

from framework.methodology.state import ROOT, digest, read_json, write_json
from teacher_wide_numeric import Catalog, WIDTH, load_model, logits, verify_adapter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = read_json(parser.parse_args().config)
    for path, checksum in config["inputs"].items():
        if digest(ROOT / path) != checksum:
            raise ValueError(f"Experiment input changed: {path}")
    if config["width"] != WIDTH or config["mode"] != "fit":
        raise ValueError("Expected a 200-candidate fit")

    started = perf_counter()
    catalog = Catalog(ROOT / config["catalog"])
    model, option_ids = load_model(config)
    torch = model.torch
    functional = torch.nn.functional
    torch.manual_seed(config["seed"])
    teacher = config["teacher"]
    verify_adapter(teacher)
    model.model.load_adapter(ROOT / teacher["path"], adapter_name="teacher")
    model.model.set_adapter("reference")
    network = model.model.get_base_model()
    network.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    params = [weight for weight in model.model.parameters() if weight.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=config["learning_rate"])
    rows = read_json(ROOT / config["training"])
    output = ROOT / config["output"]
    stop = datetime.fromisoformat(config["stop_at"])
    temperature = config["temperature"]
    fit_rows, checkpoints, losses = [], [], []
    steps = max_tokens = trusted_count = 0

    def save():
        path = output.parent / f"{config['id']}-step-{steps:04d}"
        model.model.save_pretrained(path, selected_adapters=["reference"])
        folder = path / "reference"
        torch.save(optimizer.state_dict(), folder / "optimizer.pt")
        checkpoints.append({"steps": steps, "examples": len(fit_rows), "path": folder.relative_to(ROOT).as_posix(),
                            "files": {item.name: digest(item) for item in sorted(folder.iterdir()) if item.is_file()}})
        write_json(output, {"model": config["models"][0]["id"], "width": WIDTH, "checkpoints": checkpoints,
                            "updates": steps, "examples": len(fit_rows),
                            "independent_groups": len({row["family"] for row in fit_rows}),
                            "branches": len({row["family"].split("/")[0] for row in fit_rows}),
                            "origins": Counter(row["origin"] for row in fit_rows),
                            "languages": Counter(row["language"] for row in fit_rows),
                            "review_rows": sum(row["target"] == 0 for row in fit_rows),
                            "trusted_reference_rows": trusted_count, "maximum_prompt_tokens": max_tokens,
                            "loss_first": fmean(losses[:8]), "loss_recent": fmean(losses[-8:]),
                            "seconds": perf_counter() - started, "peak_gpu_bytes": torch.cuda.max_memory_allocated()})
        print(f"Checkpoint {steps}, trained on {len(fit_rows)} product groups, {trusted_count} reliable reference scores.",
              flush=True)

    for start in range(0, len(rows), config["batch_size"]):
        if datetime.now(timezone.utc) >= stop or steps >= config["max_steps"]:
            break
        batch = rows[start:start + config["batch_size"]]
        target = torch.tensor([row["target"] for row in batch], device=model.device)
        model.model.set_adapter("teacher")
        model.model.eval()
        with torch.no_grad():
            teacher_full, _ = logits(model, batch, catalog)
            teacher_options = teacher_full[:, option_ids]
            best = teacher_options.topk(2)
            reliable = (best.indices[:, 0] == target) & (
                best.values[:, 0] - best.values[:, 1] >= config["teacher_margin"])
            probabilities = functional.softmax(teacher_options / temperature, dim=1)
        optimizer.zero_grad(set_to_none=True)
        model.model.set_adapter("reference")
        model.model.train()
        full, tokens = logits(model, batch, catalog)
        numeric = full[:, option_ids]
        scored_target = numeric.gather(1, target[:, None]).squeeze(1)
        classes = numeric[:, 1:].clone()
        classes.scatter_(1, target.sub(1).clamp_min(0)[:, None], float("-inf"))
        alternative = classes.amax(dim=1)
        best_class = numeric[:, 1:].amax(dim=1)
        is_exact = target != 0
        review = numeric[:, 0]
        margins = config["selection_loss"]
        exact_margin = functional.softplus(alternative - scored_target + margins["catalog_rival_margin"])
        exact_review_margin = functional.softplus(review - scored_target + margins["exact_over_review_margin"])
        ambiguity_margin = functional.softplus(best_class - review + margins["review_over_exact_margin"])
        selectivity = torch.where(is_exact, 0.65 * exact_margin + 0.35 * exact_review_margin, ambiguity_margin)
        supervised = (0.7 * functional.cross_entropy(numeric, target)
                      + 0.12 * functional.cross_entropy(full, option_ids[target])
                      + 0.3 * selectivity.mean())
        row_kl = functional.kl_div(functional.log_softmax(numeric / temperature, dim=1),
                                   probabilities, reduction="none").sum(dim=1)
        retention = (row_kl * reliable).sum() / reliable.sum().clamp_min(1)
        loss = supervised + config["distillation_weight"] * temperature**2 * retention
        if not torch.isfinite(loss):
            raise ArithmeticError("Non-finite wide distillation loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        steps += 1
        max_tokens = max(max_tokens, tokens)
        trusted_count += int(reliable.sum())
        losses.append(float(loss.detach()))
        fit_rows.extend(batch)
        if steps in config["checkpoint_steps"]:
            save()
    if steps and (not checkpoints or checkpoints[-1]["steps"] != steps):
        save()
    if not checkpoints:
        raise TimeoutError("No permitted CUDA update completed")


if __name__ == "__main__":
    main()
