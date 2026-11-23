"""Fit a small LFM3 adapter on both positions of the sealed comparison prompt."""

import argparse
from collections import Counter
from hashlib import sha256
from importlib import import_module
from math import isfinite
from pathlib import Path
from random import Random
import re
from resource import RUSAGE_SELF, getrusage
import sys
from time import monotonic

from adapter_trials import verified_adapter_directory
from archive_trial import reader
from choice_fit_state import FIT_STATE, restore_fit_state, save_fit_state
from framework.datasets.registry import read_jsonl
from framework.experiments.runner import now
from framework.methodology.state import ROOT, digest, read_json, write_json
from framework.release_management.releases import verify
from long_trial import TASK, page
from train import adapter_targets


PREFIX = "Selected option:"


def ordered_examples(rows, seed, steps, review_every, native_every):
    if min(review_every, native_every) < 2 or steps <= 0:
        raise ValueError("A balanced fit needs independent synthetic, native and review supervision")
    native = [row for row in rows if row["target"] == "B" and row["origin"] == "native_provisional_training"]
    synthetic = [row for row in rows if row["target"] == "B" and row["origin"] == "catalog_grounded_synthetic"]
    controls = [row for row in rows if row["target"] == "X"]
    rng = Random(seed)
    for bucket in (native, synthetic, controls):
        rng.shuffle(bucket)
    needed_controls = steps // review_every
    needed_positives = steps - needed_controls
    needed_native = needed_positives // native_every
    if len(native) < needed_native or len(synthetic) < needed_positives - needed_native or len(controls) < needed_controls:
        raise ValueError("The fit needs a distinct registered product group for every update")
    scheduled = []
    positives = 0
    for step in range(1, steps + 1):
        if step % review_every == 0:
            scheduled.append(controls.pop())
        else:
            positives += 1
            scheduled.append(native.pop() if positives % native_every == 0 else synthetic.pop())
    return scheduled


def scores(model, adapted, conversation, tokens):
    request = [*conversation, {"role": "assistant", "content": PREFIX}]
    encoded = model.tokenizer.apply_chat_template(
        request, tokenize=True, continue_final_message=True, enable_thinking=False,
        return_dict=True, return_tensors="pt",
    ).to(model.device)
    return adapted(**encoded, use_cache=False, logits_to_keep=1).logits[0, -1, tokens].float()


def validate_rows(rows, catalog):
    if any(len({row[key] for row in rows}) != len(rows) for key in ("id", "group", "sha256_evidence")):
        raise ValueError("Comparison supervision repeats input groups or normalized evidence")
    for row in rows:
        paths = row["options"]
        expected = row["expected"]
        if (len(set(paths)) != 2 or len(paths) != 2 or any(path.count("/") != 3 or path not in catalog.nodes for path in paths)
                or row["target"] != ("B" if expected else "X") or expected and expected != paths[1]
                or sha256(row["evidence"].encode()).hexdigest() != row["sha256_evidence"]):
            raise ValueError("Invalid verified comparison or catalog target")
        if without_leaf := row.get("withheld_options"):
            if (not expected or without_leaf[0] != paths[0] or len(set(without_leaf)) != 2
                    or len(without_leaf) != 2 or expected in without_leaf
                    or any(leaf.count("/") != 3 or leaf not in catalog.nodes for leaf in without_leaf)):
                raise ValueError("A withholding target must retain the same group and omit the exact leaf")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True, type=Path)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--deadline", required=True, type=float)
    args = parser.parse_args()
    from peft import LoraConfig, PeftModel, get_peft_model

    spec = read_json(args.spec)
    number, folder = spec["round"], args.spec.parent
    session = read_json(folder / "progress.json")
    configuration = spec["paired_fit"]
    audited = session["rounds"][configuration["curriculum_round"] - 1]
    data = audited["data"]
    source = (ROOT / data["path"]).resolve()
    if (audited["status"] != "measured" or not audited.get("teacher_review") or data["split"] != "train"
            or not source.is_relative_to(folder.resolve()) or data["sha256"] != configuration["curriculum_sha256"]
            or digest(source) != configuration["curriculum_sha256"]):
        raise ValueError("Training requires the complete and reviewed A/B/X dataset")
    rows = read_jsonl(source)
    if len(rows) != data["records"]:
        raise ValueError("The retained curriculum count changed")
    descriptor = configuration["candidate"]
    bundle = (ROOT / descriptor["path"]).resolve()
    if (not bundle.is_relative_to(ROOT / ".artifacts/releases/product-classification")
            or digest(bundle / "manifest.json") != descriptor["manifest_sha256"]):
        raise ValueError("The sealed comparison package changed")
    manifest = verify(bundle)
    if manifest["catalog"]["sha256"] != data["catalog_sha256"]:
        raise ValueError("The training labels use a different catalog")
    namespace = "paired_choice_fit"
    reader(bundle, namespace)
    engine = import_module(f"{namespace}.classifier").Classifier(bundle, args.model_dir)
    messages = import_module(f"{namespace}.semantic").messages
    instructions = (bundle / "instructions/compare-two-options.md").read_text(encoding="utf-8")
    validate_rows(rows, engine.catalog)
    engine.warm()
    model, training = engine.model, configuration["training"]
    torch = model.torch
    seed, steps = training["seed"], training["steps"]
    schedule = ordered_examples(rows, seed, steps, training["review_every"], training["native_every"])
    withhold_every = training.get("withhold_every", 0)
    if withhold_every and (type(withhold_every) is not int or withhold_every < 2
                           or not data.get("review_contrasts") or not data.get("parent_sha256")):
        raise ValueError("Matched withholding requires a checked derivative of the comparison inventory")
    rate = training["learning_rate"]
    rank = training["rank"]
    if not isfinite(rate) or rate <= 0 or rank <= 0:
        raise ValueError("Invalid LoRA geometry or learning rate")
    targets = adapter_targets(training["attention_layers"])
    if sum(bool(re.fullmatch(targets, name)) for name, _ in model.model.named_modules()) != 2 * len(training["attention_layers"]):
        raise ValueError("The pinned LFM3 architecture changed its LoRA targets")
    tokens = [model.tokenizer.encode(f" {letter}", add_special_tokens=False) for letter in "ABX"]
    if any(len(part) != 1 for part in tokens):
        raise ValueError("The pinned tokenizer cannot supervise the exact A/B/X answer continuations")
    torch.manual_seed(seed)
    rng = Random(seed)
    recipe = {"training": training, "bundle_sha256": descriptor["manifest_sha256"], "device": model.device,
              "dataset_sha256": data["sha256"], "prefix": PREFIX, "objective": "paired_assistant_prefix"}
    resume = configuration.get("resume")
    offset, previous_directory = 0, None
    if resume:
        previous = session["rounds"][resume["round"] - 1]
        checkpoint = resume["checkpoint"]
        offset = checkpoint["steps"]
        if (not previous.get("teacher_review") or previous["status"] not in {"measured", "partial"}
                or previous["checkpoints"][str(offset)] != checkpoint or checkpoint["dataset_sha256"] != data["sha256"]
                or not 0 < offset < steps):
            raise ValueError("Continue from a reviewed checkpoint of an identical fit")
        previous_directory = verified_adapter_directory(ROOT, checkpoint)
        adapted = PeftModel.from_pretrained(model.model, previous_directory, local_files_only=True, is_trainable=True)
    else:
        adapted = get_peft_model(model.model, LoraConfig(r=rank, lora_alpha=2 * rank, target_modules=targets,
                                                        lora_dropout=0.0, task_type="CAUSAL_LM"))
    adapted.train()
    parameters = [value for value in adapted.parameters() if value.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=rate)
    if previous_directory:
        restore_fit_state(torch, previous_directory / FIT_STATE, optimizer, rng, model.device, recipe, offset)
    segment = configuration.get("maximum_segment_updates", steps - offset)
    if not 1 <= segment <= steps - offset:
        raise ValueError("The selected fit segment must remain within the registered schedule")
    work = folder / f"paired-choice-fit-{number:02}"
    work.mkdir()
    events, checkpoints, counts = [], {}, Counter()
    task_report = TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html"
    result = {"round": number, "hypothesis": spec["hypothesis"], "status": "running", "started_at": now(),
              "device": model.device, "metrics": {}, "candidate": descriptor, "release_eligible": False}
    started = monotonic()

    def checkpoint():
        step = offset + len(events)
        label = f"step-{step:03}"
        path = work / label
        adapted.save_pretrained(path, safe_serialization=True)
        save_fit_state(torch, path, optimizer, rng, model.device, recipe, step)
        write_json(path / "training-progress.json", {"objective": recipe, "history": events, "targets": counts})
        checkpoints[step] = {"path": path.relative_to(ROOT).as_posix(), "steps": step,
                             "dataset_sha256": data["sha256"],
                             "files": {file.name: digest(file) for file in path.iterdir() if file.is_file()}}

    def publish(phase):
        result.update(phase=phase, updated_at=now(), training_progress={
            "steps": steps, "completed": offset + len(events), "training_offset": offset, "records": len(rows),
            "parameters": sum(value.numel() for value in parameters),
            "first_loss": events[0]["loss"] if events else 0.0,
            "last_loss": events[-1]["loss"] if events else 0.0,
            "targets": counts, "objective": recipe,
        }, checkpoints=checkpoints,
            peak_process_rss_bytes=getrusage(RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024))
        write_json(folder / f"result-{number:02}.json", result)
        page(task_report, session, result)

    publish("Fitting one product group in both answer orders per update")
    last = monotonic()
    choice_indices = [value[0] for value in tokens]
    for step, row in enumerate(schedule[offset:offset + segment], offset + 1):
        if monotonic() >= args.deadline - 18:
            break
        position = step - step // training["review_every"]
        withheld = bool(withhold_every and row["expected"] and position % withhold_every == 0
                        and row.get("withheld_options"))
        options = row["withheld_options"] if withheld else row["options"]
        first, reversed_order = [messages(instructions, row["evidence"], engine.catalog, paths)
                                 for paths in (options, options[::-1])]
        optimizer.zero_grad(set_to_none=True)
        left = scores(model, adapted, first, choice_indices)
        right = scores(model, adapted, reversed_order, choice_indices)[[1, 0, 2]]
        index = 1 if row["target"] == "B" and not withheld else 2
        target = torch.tensor([index], device=model.device)
        average = (left + right) / 2
        individual = (torch.nn.functional.cross_entropy(left.unsqueeze(0), target)
                      + torch.nn.functional.cross_entropy(right.unsqueeze(0), target)) / 2
        loss = (torch.nn.functional.cross_entropy(average.unsqueeze(0), target) + individual) / 2
        if not torch.isfinite(loss):
            raise ValueError("The adapter produced a non-finite training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
        optimizer.step()
        counts[row["origin"]] += 1
        counts["review" if index == 2 else "supported"] += 1
        counts["withheld_review"] += withheld
        events.append({"step": step, "loss": float(loss.detach()), "elapsed": monotonic() - started,
                       "origin": row["origin"], "target": "X" if index == 2 else row["target"],
                       "withheld": withheld})
        if step % training["checkpoint_every"] == 0:
            checkpoint()
        if monotonic() - last >= 10:
            last = monotonic()
            publish(f"Completed {step} paired LoRA optimizer updates")
    if events and offset + len(events) not in checkpoints:
        checkpoint()
    if checkpoints:
        result["adapter"] = checkpoints[max(checkpoints)]
    result.update(status="measured" if len(events) == segment else "partial" if events else "unmeasured",
                  finished_at=now())
    publish("Saved the position-balanced LoRA checkpoints and recorded real optimizer updates")


if __name__ == "__main__":
    main()
