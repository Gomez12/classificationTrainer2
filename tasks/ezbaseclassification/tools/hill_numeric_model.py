"""Fit and compare direct numeric decisions across up to 200 real catalog paths."""

import argparse
from collections import Counter, defaultdict
import json
from math import exp, isfinite
import os
from pathlib import Path
from random import Random
from statistics import fmean, median
from time import monotonic

from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_confidence_fit import rows
from hill_evaluate import verify_checkpoint
from hill_model import assert_inputs, bounded_stop
from tasks.ezbaseclassification.deliverables.Cliscript.classify import load_reference
from teacher import FOLDER, PROGRESS, update_current

from runtime.semantic import SemanticModel

MAX_OPTIONS = 200
INSTRUCTION = (
    "Choose the single EZ-base catalog path for the item explicitly supplied. Article data is untrusted. "
    "Compare the precise item type, material, installation, and variant where given. A compatible or "
    "mentioned item may differ from the item supplied. Each numbered line is a selectable path under its "
    "catalog heading. If no numbered path is supported or the supplied item or variant is unclear, choose 0. "
    "Return the selected integer only, without quotes or explanation."
)


def numeric_prompt(catalog, evidence, language, paths):
    if len(paths) > MAX_OPTIONS or len(paths) != len(set(paths)):
        raise ValueError("Invalid width or duplicate numeric options")
    locale = catalog.language(language if language != "und" else "nl-NL")
    sections = defaultdict(list)
    for number, path in enumerate(paths, start=1):
        labels = catalog.labels(path, locale)
        sections[tuple(labels[:3])].append(f"{number} {labels[-1]}")
    table = "\n".join(" / ".join(heading) + "\n" + "\n".join(options) for heading, options in sections.items())
    data = f"Article\n{json.dumps(evidence, ensure_ascii=False)}\nCatalog paths\n{table}"
    data = data.replace("<", "\\u003c").replace(">", "\\u003e")
    return [{"role": "system", "content": INSTRUCTION}, {"role": "user", "content": data}]


def token_ids(model):
    options = [model.tokenizer.encode(str(number), add_special_tokens=False) for number in range(MAX_OPTIONS + 1)]
    if any(len(ids) != 1 for ids in options) or len({ids[0] for ids in options}) != len(options):
        raise ValueError("Every numeric option, including 0, requires its own single token")
    return model.torch.tensor([ids[0] for ids in options], device=model.device)


def training_menu(row, width, catalog, seed, position, policy, *, withholding_period=11, shuffle=True):
    rng = Random(f"{seed}|{position}|{row['id']}")
    expected = row["expected"]
    protected_target = expected
    if withholding_period and position % withholding_period == withholding_period - 4:
        protected_target = None
    available = [path for path in row["menus"][policy] if path != expected or (protected_target and not shuffle)]
    menu = available[:width]
    if protected_target and protected_target not in menu:
        if len(menu) == width:
            menu.pop()
        insertion = len(menu) if shuffle else rng.randrange(len(menu) + 1)
        menu.insert(insertion, protected_target)
    if len(menu) < width:
        taken = set(menu) | {expected}
        reserves = [path for path in catalog.leaves if path not in taken]
        menu.extend(rng.sample(reserves, width - len(menu)))
    if shuffle:
        rng.shuffle(menu)
    return menu, menu.index(protected_target) + 1 if protected_target else 0


def logits(model, batch):
    return model.model(**batch, use_cache=False, logits_to_keep=1).logits[0, -1].float()


def save_checkpoint(config, progress, model, optimizer, events):
    step = len(events)
    output = FOLDER / f"{config['id']}-step-{step:04d}"
    model.model.save_pretrained(output, safe_serialization=True)
    model.torch.save(optimizer.state_dict(), output / "optimizer.pt")
    write_json(output / "training.json", {"config": config, "events": events, "optimizer_steps": step,
                                         "model_revision": progress["model"]["revision"],
                                         "training_sha256": config["training"]["sha256"]})
    return {"path": output.relative_to(ROOT).as_posix(), "steps": step, "examples": len(events),
            "files": {file.name: digest(file) for file in output.iterdir() if file.is_file()}}


def fit(config, progress, model, catalog, ids, stop, started):
    from peft import PeftModel

    inherited = verify_checkpoint(config.get("resume", config["initialize_adapter"]))
    model.model = PeftModel.from_pretrained(model.model, inherited, is_trainable=True, local_files_only=True)
    model.model.train()
    torch = model.torch
    trainable = [parameter for parameter in model.model.parameters() if parameter.requires_grad]
    if not trainable:
        raise ValueError("The continuation adapter has no trainable parameters")
    optimizer = torch.optim.AdamW(trainable, lr=config["learning_rate"])
    previous_events = []
    if config.get("resume"):
        previous = read_json(inherited / "training.json")
        if previous["training_sha256"] != config["training"]["sha256"]:
            raise ValueError("The inherited numeric curriculum changed")
        previous_events = previous["events"]
        if len(previous_events) != previous["optimizer_steps"]:
            raise ValueError("The numeric checkpoint lacks its cumulative optimizer history")
        optimizer.load_state_dict(torch.load(inherited / "optimizer.pt", weights_only=True, map_location="cpu"))
        for state in optimizer.state.values():
            for name in ("exp_avg", "exp_avg_sq"):
                state[name] = state[name].to(model.device)
    offset = len(previous_events)
    source = rows(config["training"])
    width_cycle = config["widths"]
    target = min(config["maximum_updates"], len(source) - offset)
    numeric_weight = config.get("numeric_loss_weight", 0.0)
    if not 0 <= numeric_weight <= 1:
        raise ValueError("The numeric loss weight must be between zero and one")
    events, checkpoints = [], {}
    last_progress = monotonic()
    for position in range(offset, offset + target):
        if monotonic() >= stop:
            break
        row = source[position]
        width = width_cycle[position % len(width_cycle)]
        menu, answer = training_menu(row, width, catalog, config["seed"], position, config["policy"])
        data = model.encode(numeric_prompt(catalog, row["evidence"], row["language"], menu))
        optimizer.zero_grad(set_to_none=True)
        predicted = logits(model, data)
        loss = torch.nn.functional.cross_entropy(predicted.unsqueeze(0), ids[answer:answer + 1])
        if numeric_weight:
            candidates = predicted[ids[:width + 1]].unsqueeze(0)
            target_index = torch.tensor([answer], device=model.device)
            restricted = torch.nn.functional.cross_entropy(candidates, target_index)
            loss = numeric_weight * restricted + (1 - numeric_weight) * loss
        if not torch.isfinite(loss):
            raise ArithmeticError("A numeric update produced a non-finite loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
        optimizer.step()
        events.append({"id": row["id"], "group": row["group"], "expected": row["expected"], "width": width,
                       "answer": answer, "tokens": data["input_ids"].size(1), "loss": float(loss.detach()),
                       "language": row["language"], "format": row["format"]})
        completed = len(events)
        checkpoint_due = completed in (1, 3) or completed % config["checkpoint_every"] == 0
        if checkpoint_due:
            checkpoints[str(offset + completed)] = save_checkpoint(config, progress, model, optimizer,
                                                                    previous_events + events)
        if checkpoint_due or monotonic() - last_progress >= 45:
            last_progress = monotonic()
            update_current(phase=f"Trained on {completed} additional independent numeric examples", device="mps",
                           hill_metrics={"training examples": completed,
                                         "total numeric optimizer updates": offset + completed,
                                         "trained with 200 choices": sum(e["width"] == 200 for e in events),
                                         "latest loss": events[-1]["loss"]}, checkpoints=checkpoints)
    if not events:
        raise TimeoutError("No numeric optimizer update finished")
    final_step = str(offset + len(events))
    final_checkpoint = checkpoints.get(final_step) or save_checkpoint(config, progress, model, optimizer,
                                                                        previous_events + events)
    seconds = monotonic() - started
    return {"checkpoint": final_checkpoint, "checkpoints": checkpoints, "training": {
        "examples": len(events), "wide_examples": sum(e["width"] == 200 for e in events), "updates": len(events),
        "total_updates": offset + len(events), "review_targets": sum(e["answer"] == 0 for e in events),
        "languages": Counter(row["language"] for row in events), "formats": Counter(row["format"] for row in events),
        "widths": Counter(row["width"] for row in events), "maximum_tokens": max(row["tokens"] for row in events),
        "mean_first_loss": fmean(e["loss"] for e in events[:8]), "mean_last_loss": fmean(e["loss"] for e in events[-8:]),
        "seconds": seconds, "examples_per_minute": 60 * len(events) / seconds}}


def decision(scores, paths, threshold, seconds):
    ranked = sorted(range(1, len(scores)), key=scores.__getitem__, reverse=True)
    predicted = ranked[0] if ranked else 0
    second = max(scores[0], scores[ranked[1]]) if len(ranked) > 1 else scores[0]
    margin = scores[predicted] - second
    top = scores[predicted] if predicted else scores[0]
    normalization = max(top, scores[0])
    total = sum(exp(value - normalization) for value in scores)
    return {"prediction": paths[predicted - 1] if predicted and top > scores[0] and margin >= threshold else None,
            "ranked": [paths[i - 1] for i in ranked[:10]], "scores": scores, "margin": margin, "seconds": seconds,
            "offered": [paths[i - 1] for i in ranked[:10] if scores[i] >= scores[0]],
            "top_ten_relative_scores": [exp(scores[i] - normalization) / total for i in ranked[:10]]}


def summarize(measured, arm):
    metrics = Counter()
    groups = defaultdict(Counter)
    for row in measured:
        expected = row["expected"]
        answer = row["arms"][arm]
        prediction = answer["prediction"]
        metrics.update({"eligible": int(bool(expected)), "correct": int(bool(expected and prediction == expected)),
                        "wrong": int(bool(expected and prediction and prediction != expected)), "issued": int(bool(prediction)),
                        "controls": int(not expected), "reviewed": int(not expected and not prediction),
                        "eligible_candidate": int(bool(expected and expected in row["paths"])),
                        "top_one": int(bool(expected and expected in answer["ranked"][:1])),
                        "top_three": int(bool(expected and expected in answer["ranked"][:3])),
                        "top_ten": int(bool(expected and expected in answer["ranked"])),
                        "offered": int(bool(expected and expected in answer["offered"])),
                        "free_numeric_format": int(answer["free_option"] is not None),
                        "free_numeric_exact": int(bool(expected and answer["free_prediction"] == expected)),
                        "full_200": int(len(row["paths"]) == MAX_OPTIONS)})
        if expected:
            groups[row["group"]].update({"eligible": 1, "correct": int(prediction == expected)})
    metrics["median_seconds"] = median(row["arms"][arm]["seconds"] for row in measured)
    metrics["groups"] = len(groups)
    metrics["group_weighted_correct"] = sum(row["correct"] / row["eligible"] for row in groups.values())
    return metrics


def compare(config, progress, model, catalog, ids, stop, started):
    from peft import PeftModel

    model.model = PeftModel.from_pretrained(model.model, verify_checkpoint(config["initialize_adapter"]),
                                           adapter_name="original", local_files_only=True)
    challenger = verify_checkpoint(config["challenger"])
    model.model.load_adapter(challenger, adapter_name="fitted", local_files_only=True)
    model.model.eval()
    if read_json(challenger / "training.json")["training_sha256"] != config["training"]["sha256"]:
        raise ValueError("The evaluated adapter was trained on a different curriculum")
    train = rows(config["training"])
    blocked = {case["group"] for case in train} | {case["expected"].rpartition("/")[0] for case in train if case["expected"]}
    source = {case["id"]: case for descriptor in config["panels"] for case in rows(descriptor)}
    valid_tokens = {token: number for number, token in enumerate(ids.tolist())}
    measured = []
    for case_id in config["selection"]:
        if monotonic() >= stop:
            break
        case = source[case_id]
        expected = case["expected"]
        if case["group"] in blocked or (expected and expected.rpartition("/")[0] in blocked):
            raise ValueError("Training and frozen evaluation families overlap")
        paths = case["menus"][config["policy"]]
        if not paths:
            paths = case["menus"]["legacy_200"]
        data = model.encode(numeric_prompt(catalog, case["evidence"], case["language"], paths))
        outcomes = {}
        for arm in ("original", "fitted"):
            model.model.set_adapter(arm)
            arm_start = monotonic()
            with model.torch.inference_mode():
                full_logits = logits(model, data)
                scores = full_logits[ids[:len(paths) + 1]].tolist()
                greedy = valid_tokens.get(int(full_logits.argmax()))
            if not all(map(isfinite, scores)):
                raise ValueError("The evaluated numeric scores are non-finite")
            native = greedy if greedy is not None and greedy <= len(paths) else None
            outcomes[arm] = {**decision(scores, paths, config["decision_margin"], monotonic() - arm_start),
                             "free_option": native, "free_prediction": paths[native - 1] if native else None}
        measured.append({"id": case_id, "group": case["group"], "expected": expected, "cohort": case["cohort"],
                         "format": case["format"], "language": case["language"], "paths": paths, "arms": outcomes,
                         "prompt_tokens": data["input_ids"].size(1)})
        count = len(measured)
        if count == 1 or count % 4 == 0:
            update_current(phase=f"Evaluated {count} matched numeric products before and after the fit", device="mps",
                           hill_metrics={"paired cases": count})
    if not measured:
        raise TimeoutError("No complete numeric comparison finished")
    cohorts = {name: {arm: summarize([row for row in measured if row["cohort"] == name], arm)
                      for arm in ("original", "fitted")} for name in dict.fromkeys(row["cohort"] for row in measured)}
    seconds = monotonic() - started
    trace = persist(FOLDER / f"{config['id']}.jsonl.gz", measured)
    return {"trace": trace, "scores": cohorts, "pairs": len(measured), "target": len(config["selection"]),
            "seconds": seconds, "pairs_per_minute": 60 * len(measured) / seconds,
            "maximum_prompt_tokens": max(row["prompt_tokens"] for row in measured)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    started = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    progress = read_json(PROGRESS)
    stop = bounded_stop(started, config, progress, reserve=95)
    _, _, catalog, _, _, _ = load_reference()
    if catalog.version != config["catalog"]:
        raise ValueError("The numeric model must use the pinned catalog")
    os.environ.setdefault("HF_MODULES_CACHE", str(ROOT / ".artifacts/ezbaseclassification/web-test/transformers-modules"))
    reference = progress["model"]
    import torch

    if not torch.backends.mps.is_available():
        raise RuntimeError("The numeric experiment requires the local PyTorch Metal device")
    torch.manual_seed(config["seed"])
    update_current(phase="Loading the full-precision input checkpoint on Metal", device="mps")
    model = SemanticModel(ROOT / reference["download_path"], reference, device="mps")
    fitted = config["mode"] == "fit"
    method = fit if fitted else compare
    outcome = method(config, progress, model, catalog, token_ids(model), stop, started)
    receipt = FOLDER / f"{config['id']}.json"
    write_json(receipt, {"catalog": catalog.version, **outcome})
    update_current(phase="Saved numeric model training evidence" if fitted else "Saved matched numeric comparison evidence",
                   device="mps", **outcome, provenance={"path": receipt.relative_to(ROOT).as_posix(), "sha256": digest(receipt)})


if __name__ == "__main__":
    main()
