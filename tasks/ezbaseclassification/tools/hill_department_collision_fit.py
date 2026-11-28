"""Adapt the current CPU LoRA on verified training-only catalog contrasts."""

import argparse
from collections import Counter
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from statistics import fmean
import sys
from time import monotonic

from baseline import LETTERS, PROMPT
from breadth_retrieval import normalized_rows
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_department_collision_compare import with_departments
from hill_evaluate import verify_checkpoint
from hill_model import assert_inputs, bounded_stop, conversation, load_components, option_token_ids
from teacher import FOLDER, PROGRESS, RELEASE, update_current


def verify_training_families(cases, inherited_families, protected):
    if inherited_families & protected:
        raise ValueError("The inherited adapter contains protected families")
    fitted = set()
    for row in cases:
        scope = {row["group"]}
        if contrast := row.get("contrast_group"):
            if contrast in scope:
                raise ValueError("A cross-family contrast needs a distinct group")
            scope.add(contrast)
        labels = [row["expected"]] if row["expected"] else row.get("possible_leaves", ())
        if (scope & fitted or scope - inherited_families or
                any(label.rpartition("/")[0] not in scope for label in labels)):
            raise ValueError("A training case repeats a family or contains an unregistered label")
        fitted.update(scope)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    progress = read_json(PROGRESS)
    stop = bounded_stop(started, config, progress, reserve=45)
    directory = verify_checkpoint(config["adapter"])
    parent = read_json(directory / "training.json")
    if parent["model_revision"] != progress["model"]["revision"]:
        raise ValueError("The adapter was fitted against a different base model revision")
    inherited_families = {row["group"] for row in parent["events"]}
    protected = set(read_json(ROOT / config["protected_families"])["family_ids"])
    cases = list(normalized_rows(config["training"]))
    verify_training_families(cases, inherited_families, protected)

    sys.path.insert(0, str(RELEASE))
    from peft import PeftModel
    from runtime.catalog import Catalog

    catalog = Catalog(ROOT / config["current_catalog"])
    leaf_set = set(catalog.leaves)
    _, product_type, model = load_components(progress, device="cpu")
    torch = model.torch
    torch.set_num_threads(config["cpu_threads"])
    torch.manual_seed(config["seed"])
    adapter = PeftModel.from_pretrained(model.model, directory, is_trainable=True, local_files_only=True,
                                       torch_device="cpu").train()
    trainable = [parameter for parameter in adapter.parameters() if parameter.requires_grad]
    if not trainable:
        raise ValueError("The inherited LoRA has no trainable parameters")
    optimizer = torch.optim.AdamW(trainable, lr=config["learning_rate"])
    instruction = PROMPT.read_text()
    symbols = LETTERS + "X"
    token_ids = option_token_ids(model, symbols)
    width = max(map(len, token_ids))
    indices = torch.tensor([tokens + tokens[:1] * (width - len(tokens)) for tokens in token_ids])
    events, losses = [], []
    offsets = config.get("start_at", 0)
    selected = cases[offsets:offsets + config["target_examples"]]
    if not selected:
        raise ValueError("The frozen training cursor does not contain further cases")
    inherited_step = parent["optimizer_steps"]

    def save_checkpoint():
        step = inherited_step + len(events)
        output = FOLDER / f"{config['id']}-step-{step:04d}"
        adapter.save_pretrained(output, safe_serialization=True)
        torch.save(optimizer.state_dict(), output / "optimizer.pt")
        write_json(output / "training.json", {"config": config, "model_revision": parent["model_revision"],
                   "training_sha256": config["training"]["sha256"], "optimizer_steps": step,
                   "initialized_from_steps": inherited_step, "events": parent["events"] + events,
                   "run_losses": losses})
        return {"path": output.relative_to(ROOT).as_posix(), "steps": step,
                "examples": len(parent["events"]) + len(events),
                "files": {item.name: digest(item) for item in output.iterdir() if item.is_file()}}

    backprop_seconds = 0.0
    for row in selected:
        if monotonic() >= stop:
            break
        menu = row["menu"]
        if len(menu) != len(LETTERS) or len(set(menu)) != len(menu) or set(menu) - leaf_set:
            raise ValueError("A training case does not contain eight distinct valid catalog options")
        target = row["expected"]
        answer = LETTERS[menu.index(target)] if target else "X"
        messages = conversation(row, menu, instruction, product_type, catalog)
        if config["department_options"]:
            messages = with_departments(messages, menu, catalog, row["language"])
        data = model.encode(messages)
        step_started = monotonic()
        optimizer.zero_grad(set_to_none=True)
        logits = adapter(**data, use_cache=False, logits_to_keep=1).logits[:, -1]
        values = logits[:, indices.flatten()].reshape(1, len(symbols), width).amax(dim=-1)
        loss = torch.nn.functional.cross_entropy(values, torch.tensor([symbols.index(answer)]))
        if not torch.isfinite(loss):
            raise ArithmeticError("The classification loss became non-finite")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
        optimizer.step()
        backprop_seconds += monotonic() - step_started
        losses.append(float(loss.detach()))
        events.append({key: row[key] for key in ("id", "group", "expected", "format", "fixture_language")}
                      | {"answer": answer, "options": menu, "training_variant": row["scope_evidence"]})
        if len(events) % 8 == 0:
            update_current(phase=f"Completed {len(events)} CPU adaptation updates", device="cpu",
                           training={"examples_this_run": len(events), "latest_loss": losses[-1]})
    if not events:
        raise TimeoutError("The CPU adaptation produced no optimizer updates")
    checkpoint = save_checkpoint()
    training = {"updates_this_run": len(events), "examples_this_run": len(events),
                "completed_updates": checkpoint["steps"], "loss_first_eight": fmean(losses[:8]),
                "loss_last_eight": fmean(losses[-8:]), "optimizer_seconds": backprop_seconds,
                "peak_rss_bytes": getrusage(RUSAGE_SELF).ru_maxrss, "answers": Counter(row["answer"] for row in events)}
    path = FOLDER / f"{config['id']}.json"
    write_json(path, {"training": training, "checkpoint": checkpoint,
                      "range": [offsets, offsets + len(events)], "seconds": monotonic() - started})
    update_current(phase=f"Saved {len(events)} CPU adaptation updates", device="cpu", training=training,
                   provenance={"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)})


if __name__ == "__main__":
    main()
