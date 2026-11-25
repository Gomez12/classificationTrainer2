"""Fit a bounded EZ-base family retrieval adapter on protected-split-safe pairs."""

import argparse
from collections import Counter
from pathlib import Path
import re
from time import monotonic

from breadth_retrieval import normalized_rows
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_evaluate import verify_checkpoint
from hill_model import assert_inputs, bounded_stop, diversity_order, load_components
from hill_semantic_family_index import family_text
from hill_semantic_family_recall import product_text
from teacher import FOLDER, PROGRESS, update_current


def pooled(model, adapted, texts, max_tokens):
    tokenizer = model.tokenizer
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    encoded = tokenizer(texts, padding=True, truncation=True, max_length=max_tokens,
                        return_tensors="pt").to(model.device)
    hidden = adapted.get_base_model().model(**encoded, use_cache=False).last_hidden_state
    mask = encoded["attention_mask"].unsqueeze(-1).float()
    averages = (hidden.float() * mask).sum(dim=1) / mask.sum(dim=1)
    return model.torch.nn.functional.normalize(averages, dim=-1)


def schedule_rows(source, guard, exclude, limit, seed):
    blocked = set(guard["family_ids"])
    blocked_leaves = set(guard["blocked_leaves"])
    positives = []
    for row in normalized_rows(source):
        leaf = row["expected"]
        if row["group"] in blocked or leaf in blocked_leaves:
            raise ValueError("Protected category evidence cannot enter the fit schedule")
        if leaf and leaf.rpartition("/")[0] != row["group"]:
            raise ValueError("A training article is linked to an unrelated catalog family")
        if leaf:
            positives.append(row)
    return diversity_order(positives, limit, seed, excluded=exclude)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    entered = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    progress = read_json(PROGRESS)
    stop = bounded_stop(entered, config, progress, reserve=45)
    guard = read_json(ROOT / config["guard"])
    training = config["training"]
    previous = []
    offset = 0
    resume = config.get("resume")
    if resume:
        directory = verify_checkpoint(resume)
        prior = read_json(directory / "training.json")
        if (prior["model_revision"] != progress["model"]["revision"]
                or prior["training_sha256"] != training["sha256"]
                or any(prior["config"][key] != config[key] for key in
                       ("attention_layers", "rank", "learning_rate", "batch_width", "temperature", "max_tokens"))):
            raise ValueError("The registered continuation changed the retrieval objective or model")
        previous = prior["events"]
        offset = prior["optimizer_steps"]
    exclude = {row["group"] for row in previous}
    if exclude & set(guard["family_ids"]):
        raise ValueError("The continued fit was exposed to protected families")
    rows = schedule_rows(training, guard, exclude, config["target_families"], config["seed"])
    width = config["batch_width"]
    if len(rows) < width or len({row["group"] for row in rows}) != len(rows):
        raise ValueError("The guarded fit did not supply unique family batches")
    update_current(phase=f"Prepared family-contrastive training across {len(rows):,} supplier-shaped groups",
                   training={"scheduled families": len(rows), "prior fitted families": len(exclude)})
    catalog, _, model = load_components(progress)
    from peft import LoraConfig, PeftModel, get_peft_model
    from runtime.role_retrieval import product_fields

    torch = model.torch
    if model.device != "mps":
        raise RuntimeError("The bounded retrieval fit requires the observed Metal device")
    torch.manual_seed(config["seed"])
    layers = config["attention_layers"]
    targets = r".*layers\.(?:" + "|".join(map(str, layers)) + r")\.self_attn\.(q_proj|v_proj)"
    if sum(bool(re.fullmatch(targets, name)) for name, _ in model.model.named_modules()) != 2 * len(layers):
        raise ValueError("The pinned attention module layout changed")
    if resume:
        adapted = PeftModel.from_pretrained(model.model, directory, is_trainable=True, local_files_only=True)
    else:
        rank = config["rank"]
        adapted = get_peft_model(model.model, LoraConfig(r=rank, lora_alpha=2 * rank, target_modules=targets,
                                                        lora_dropout=0.0, task_type="CAUSAL_LM"))
    adapted.train()
    params = [p for p in adapted.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=config["learning_rate"])
    if resume:
        optimizer.load_state_dict(torch.load(directory / "optimizer.pt", map_location="cpu", weights_only=True))
    events, losses, checkpoints = [], [], {}
    started = monotonic()
    last_report = started

    def save_checkpoint():
        step = offset + len(losses)
        path = FOLDER / f"{config['id']}-step-{step:04d}"
        adapted.save_pretrained(path, safe_serialization=True)
        torch.save(optimizer.state_dict(), path / "optimizer.pt")
        write_json(path / "training.json", {"config": config, "model_revision": progress["model"]["revision"],
                   "training_sha256": training["sha256"], "optimizer_steps": step,
                   "events": previous + events, "run_losses": losses, "objective": "catalog family retrieval"})
        desc = {"path": path.relative_to(ROOT).as_posix(), "steps": step, "examples": len(previous) + len(events),
                "files": {file.name: digest(file) for file in path.iterdir() if file.is_file()}}
        checkpoints[step] = desc
        return desc

    for start in range(0, len(rows) - width + 1, width):
        if monotonic() >= stop:
            break
        batch = rows[start:start + width]
        locales = [catalog.language(row["fixture_language"], row["group"]) for row in batch]
        titles = [family_text(catalog, row["group"], locale) for row, locale in zip(batch, locales, strict=True)]
        if not all(titles):
            raise ValueError("A positive catalog family has no matching locale caption")
        products = [product_text(row, product_fields) for row in batch]
        optimizer.zero_grad(set_to_none=True)
        features = pooled(model, adapted, products + titles, config["max_tokens"])
        scores = features[:width] @ features[width:].T / config["temperature"]
        target_ids = torch.arange(width, device=model.device)
        calculate_loss = torch.nn.functional.cross_entropy
        loss = (calculate_loss(scores, target_ids) + calculate_loss(scores.T, target_ids)) * 0.5
        if not torch.isfinite(loss):
            raise ArithmeticError("The contrastive fit produced a nonfinite loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        losses.append(round(float(loss.detach()), 6))
        events.extend({key: row[key] for key in ("id", "group", "expected", "format", "fixture_language")}
                      | {"source": row.get("source", row.get("layout", row["format"])), "catalog_locale": locale,
                         "native": row.get("training_variant") == "native caption corroborated"}
                      for row, locale in zip(batch, locales, strict=True))
        if len(losses) % config["checkpoint_every"] == 0:
            save_checkpoint()
        if monotonic() - last_report >= 22:
            last_report = monotonic()
            update_current(phase=f"Fitted family representations for {len(events):,} groups in {len(losses):,} updates",
                           training={"examples_this_run": len(events), "positive_families_total": len(previous) + len(events),
                                     "completed_updates": offset + len(losses), "latest_loss": losses[-1]},
                           device=model.device)
    if not losses:
        raise TimeoutError("The family retrieval fit did not complete an update")
    checkpoint = checkpoints.get(offset + len(losses)) or save_checkpoint()
    elapsed = monotonic() - started
    training_result = {"examples_this_run": len(events), "examples_total": len(previous) + len(events),
                       "updates_this_run": len(losses), "completed_updates": offset + len(losses),
                       "positive_families_total": len(previous) + len(events), "first_loss": losses[0],
                       "latest_loss": losses[-1], "native_positive_examples_this_run": sum(e["native"] for e in events),
                       "examples_per_minute": 60 * len(events) / elapsed}
    output = FOLDER / f"{config['id']}.json"
    write_json(output, {"training": training_result, "checkpoint": checkpoint, "checkpoints": checkpoints,
                        "formats": Counter(row["format"] for row in events),
                        "languages": Counter(row["fixture_language"] for row in events), "seconds": elapsed})
    update_current(phase=f"Saved a family retrieval adapter after {len(losses):,} updates", training=training_result,
                   checkpoint=checkpoint, device=model.device,
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)})


if __name__ == "__main__":
    main()
