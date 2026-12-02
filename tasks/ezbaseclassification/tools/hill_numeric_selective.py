"""Fit and compare single-prompt, 200-path numeric decisions with separate review supervision."""

import argparse
from collections import Counter
import os
from pathlib import Path
import re
from statistics import fmean
import sys
from time import monotonic

from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_confidence_fit import rows
from hill_evaluate import verify_checkpoint
from hill_model import assert_inputs, bounded_stop
from hill_numeric_data import families
from hill_numeric_margin_audit import classify_numeric
from hill_numeric_model import logits, numeric_prompt, summarize, token_ids, training_menu
from hill_numeric_review_suggestions import offer_review_alternatives, review_suggestions_loss, suggestion_metrics
from hill_numeric_suffix import SharedAdapterSuffix, load_models, selected_scores, tree_prompt
from tasks.ezbaseclassification.deliverables.Cliscript.classify import load_reference
from teacher import FOLDER, PROGRESS, update_current

from runtime.semantic import SemanticModel


def checkpoint_to_load(config):
    resume = config.get("resume")
    if not resume:
        return verify_checkpoint(config["initialize_adapter"]), []
    path = verify_checkpoint(resume)
    prior = read_json(path / "training.json")
    previous = prior["config"]
    if prior["training_sha256"] != config["training"]["sha256"] or previous["seed"] != config["seed"]:
        raise ValueError("The restored optimizer uses a different numeric schedule")
    if prior["optimizer_steps"] != len(prior["events"]):
        raise ValueError("The restored optimizer misses its history")
    return path, prior["events"]


def save(config, progress, model, optimizer, events):
    step = len(events)
    path = FOLDER / f"{config['id']}-step-{step:04d}"
    model.model.save_pretrained(path, safe_serialization=True, selected_adapters=["default"])
    model.torch.save(optimizer.state_dict(), path / "optimizer.pt")
    write_json(path / "training.json", {"events": events, "config": config, "optimizer_steps": step,
                                       "training_sha256": config["training"]["sha256"],
                                       "model_revision": progress["model"]["revision"]})
    return {"path": path.relative_to(ROOT).as_posix(), "steps": step, "examples": len(events),
            "files": {file.name: digest(file) for file in path.iterdir() if file.is_file()}}


def top_ten_loss(torch, options, target, siblings, settings):
    correct = options[target]
    alternatives = torch.cat((options[1:target], options[target + 1:]))
    boundary = alternatives.topk(10).values[-1]
    smooth_margin = torch.nn.functional.softplus
    scope = smooth_margin(boundary - correct + settings["top_ten_target"])
    if siblings:
        sibling_scores = options[list(siblings)]
        scope = (scope + smooth_margin(sibling_scores - correct + settings["sibling_target"]).mean()) / 2
    return scope


def selective_loss(torch, full_logits, ids, target, settings, siblings=(), possible=()):
    options = full_logits[ids]
    exact_ranking = target and settings.get("exact_ranking", False)
    top_ten = target and "top_ten_target" in settings
    rank_only = bool(target and (exact_ranking or settings.get("rank_focus") or top_ten))
    truth = torch.tensor([target - int(rank_only)], device=options.device)
    numeric = torch.nn.functional.cross_entropy(options[int(rank_only):].unsqueeze(0), truth)
    format_loss = torch.nn.functional.cross_entropy(full_logits.unsqueeze(0), ids[target:target + 1])
    correct = options[target]
    if target:
        other = torch.cat((options[1:target], options[target + 1:])).amax()
        sibling = torch.nn.functional.softplus(other - correct + settings["sibling_target"])
        if exact_ranking:
            family_rival = options[list(siblings)].amax() if siblings else other
            same_family = torch.nn.functional.softplus(family_rival - correct + settings["sibling_target"])
            review = torch.nn.functional.softplus(options[0] - correct + settings["class_over_review_target"])
            return numeric * 0.35 + format_loss * 0.125 + sibling * 0.25 + same_family * 0.125 + review * 0.15
        if top_ten:
            scope = top_ten_loss(torch, options, target, siblings, settings)
            ranking = numeric * 0.35 + format_loss * 0.15 + sibling * 0.15 + scope * 0.35
            weight = settings.get("positive_review_weight", 0.0)
            if not weight:
                return ranking
            review_separation = torch.nn.functional.softplus(options[0] - correct + settings["class_over_review_target"])
            return (1 - weight) * ranking + weight * review_separation
        if rank_only:
            return numeric * 0.65 + format_loss * 0.15 + sibling * 0.20
        review = options[0]
        separation = (sibling + torch.nn.functional.softplus(review - correct + settings["class_over_review_target"])) / 2
    else:
        separation = torch.nn.functional.softplus(options[1:].amax() - correct + settings["review_over_class_target"])
    primary = numeric * 0.5 + format_loss * 0.15 + separation * 0.35
    if not target and possible:
        weight = settings["review_suggestions_weight"]
        margin = settings["top_ten_target"]
        ranking = review_suggestions_loss(torch, options, possible, margin)
        return (1 - weight) * primary + weight * ranking
    return primary


def anchored_loss(torch, loss, logits, anchor, ids, target, weight):
    ranked = anchor[ids[1:]]
    original_is_correct = not target and int(anchor[ids].argmax()) == 0
    original_is_correct |= bool(target and int(ranked.argmax()) + 1 == target)
    if not original_is_correct:
        return loss, False
    if not target:
        ranked = anchor[ids]
    actual = logits[ids[1:] if target else ids]
    temperature = 2.0
    divergence = torch.nn.functional.kl_div(
        torch.nn.functional.log_softmax(actual / temperature, dim=-1),
        torch.nn.functional.softmax(ranked / temperature, dim=-1), reduction="sum",
    )
    return (1 - weight) * loss + weight * temperature**2 * divergence, True


def expand_adapter(model, directory, layers):
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
    from peft.utils.save_and_load import load_peft_weights

    selected = "|".join(str(int(layer)) for layer in layers)
    targets = rf".*layers\.(?:{selected})\.self_attn\.(q_proj|v_proj)"
    if sum(bool(re.fullmatch(targets, name)) for name, _ in model.model.named_modules()) != 2 * len(layers):
        raise ValueError("The expanded adapter targets do not match the pinned model")
    geometry = LoraConfig.from_pretrained(directory)
    geometry.target_modules = targets
    geometry.inference_mode = False
    weights = load_peft_weights(directory, device="cpu")
    adapted = get_peft_model(model.model, geometry)
    set_peft_model_state_dict(adapted, weights)
    result = get_peft_model_state_dict(adapted)
    if not weights.keys() < result.keys() or any(not model.torch.equal(value, result[name].detach().cpu())
                                                  for name, value in weights.items()):
        raise ValueError("The expanded initialization did not preserve the original adapter tensors")
    if any(bool(value.detach().count_nonzero()) for name, value in result.items() if name not in weights and ".lora_B" in name):
        raise ValueError("New adapter modules must start with zero weight contribution")
    return adapted


def put_family_rival_first(paths, answer):
    if answer != 1:
        return paths, answer
    family = paths[0].rpartition("/")[0]
    rival = next((index for index in range(1, min(len(paths), 20))
                  if paths[index].rpartition("/")[0] == family), None)
    if rival is None:
        return paths, answer
    swapped = list(paths)
    swapped[0], swapped[rival] = swapped[rival], swapped[0]
    return swapped, rival + 1


def fit(config, progress, catalog, prompt_builder, stop, started):
    from peft import PeftModel

    reference = progress["model"]
    model = SemanticModel(ROOT / reference["download_path"], reference, device="mps")
    torch = model.torch
    torch.manual_seed(config["seed"])
    directory, previous = checkpoint_to_load(config)
    if layers := config.get("expand_layers"):
        if config.get("resume"):
            raise ValueError("Expanding adapter geometry requires a new optimizer")
        model.model = expand_adapter(model, directory, layers)
    else:
        model.model = PeftModel.from_pretrained(model.model, directory, is_trainable=True, local_files_only=True)
    if target := config.get("ranking_anchor"):
        model.model.load_adapter(verify_checkpoint(target), adapter_name="ranking_anchor", local_files_only=True)
        model.model.set_adapter("default")
    if config.get("resume") and config.get("reset_optimizer"):
        raise ValueError("Use a separate initialization when resetting the optimizer")
    parameters = [parameter for parameter in model.model.parameters() if parameter.requires_grad]
    if not parameters:
        raise ValueError("The numeric fit requires trainable adapter weights")
    optimizer = torch.optim.AdamW(parameters, lr=config["learning_rate"])
    if config.get("resume"):
        optimizer.load_state_dict(torch.load(directory / "optimizer.pt", weights_only=True, map_location="cpu"))
        for state in optimizer.state.values():
            for name in ("exp_avg", "exp_avg_sq"):
                state[name] = state[name].to(model.device)
    source = rows(config["training"])
    if [row["id"] for row in source[:len(previous)]] != [row["id"] for row in previous]:
        raise ValueError("The current schedule differs from the restored training history")
    model.model.train()
    ids = token_ids(model)
    events = []
    saved = {}
    recent = monotonic()
    end = min(len(source), len(previous) + config["updates"])
    valid_paths = set(catalog.leaves)
    for position in range(len(previous), end):
        if monotonic() >= stop:
            break
        step_started = monotonic()
        row = source[position]
        possible = ()
        policy = config["policy"]
        if not row["expected"] and config["loss"].get("review_suggestions_weight"):
            recorded = tuple(dict.fromkeys(row.get("possible_leaves", ())))
            if len(recorded) == 2:
                menu = offer_review_alternatives(row["menus"][policy], recorded)
                row = {**row, "menus": {**row["menus"], policy: menu}}
                possible = recorded
        keep_periodic_order = position % 3 != 2 or not config.get("shuffle_every_third", True)
        retain_order = config.get("retain_retrieval_order", False) and keep_periodic_order
        paths, answer = training_menu(row, 200, catalog, config["seed"], position, policy,
                                      withholding_period=config["withholding_period"], shuffle=not retain_order)
        before = answer
        interval = config.get("family_rival_first_every", 0)
        if interval > 0 and position % interval == 0:
            paths, answer = put_family_rival_first(paths, answer)
        if len(set(paths)) != 200 or set(paths) - valid_paths:
            raise ValueError("Each training instruction must contain 200 valid catalog classes")
        siblings = []
        if answer and ("top_ten_target" in config["loss"] or config["loss"].get("exact_ranking")):
            family = paths[answer - 1].rpartition("/")[0]
            siblings = [index for index, path in enumerate(paths, 1)
                        if index != answer and path.rpartition("/")[0] == family]
        data = model.encode(prompt_builder(catalog, row["evidence"], row["language"], paths))
        optimizer.zero_grad(set_to_none=True)
        anchor = None
        if target:
            model.model.set_adapter("ranking_anchor")
            model.model.eval()
            with torch.no_grad():
                anchor = logits(model, data)
            model.model.set_adapter("default")
            model.model.train()
        full = logits(model, data)
        possible_ids = [paths.index(path) + 1 for path in possible]
        loss = selective_loss(torch, full, ids, answer, config["loss"], siblings, possible_ids)
        anchored = False
        if anchor is not None:
            loss, anchored = anchored_loss(torch, loss, full, anchor, ids, answer, config["ranking_anchor_weight"])
        if not bool(torch.isfinite(loss)):
            raise ArithmeticError("The selective training loss is not finite")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
        optimizer.step()
        events.append({"id": row["id"], "group": row["group"], "expected": row["expected"], "width": 200,
                       "answer": answer, "tokens": data["input_ids"].shape[1], "loss": float(loss.detach()),
                       "language": row["language"], "format": row["format"], "seconds": monotonic() - step_started,
                       "retrieval_order": retain_order and before == answer,
                       "family_rival_first": before != answer, "retained_reference_ranking": anchored,
                       "supervised_siblings": len(siblings), "supervised_review_suggestions": len(possible_ids)})
        if config.get("release_working_buffers"):
            optimizer.zero_grad(set_to_none=True)
            del data, full, loss, anchor
            torch.mps.synchronize()
            torch.mps.empty_cache()
        count = len(events)
        if count == 1 or count % 2 == 0:
            saved[str(position + 1)] = save(config, progress, model, optimizer, previous + events)
        if count == 1 or monotonic() - recent >= 50:
            recent = monotonic()
            update_current(phase=f"Fitted {count} new examples with exactly 200 numeric options", device="mps",
                           hill_metrics={"new training families": count, "cumulative updates": position + 1,
                                         "latest loss": events[-1]["loss"], "latest step seconds": events[-1]["seconds"],
                                         "Metal allocated MiB": round(torch.mps.driver_allocated_memory() / 2**20)}, checkpoints=saved)
    if not events:
        raise TimeoutError("The 200-route fit completed no optimizer updates")
    final = saved.get(str(len(previous) + len(events))) or save(config, progress, model, optimizer, previous + events)
    seconds = monotonic() - started
    return {"checkpoint": final, "checkpoints": saved, "training": {
        "new_groups": len(events), "total_updates": len(previous) + len(events), "width": 200,
        "review_targets": sum(event["answer"] == 0 for event in events),
        "family_rival_first_groups": sum(event["family_rival_first"] for event in events),
        "review_suggestion_targets": sum(bool(event["supervised_review_suggestions"]) for event in events),
        "rank_anchored_steps": sum(event["retained_reference_ranking"] for event in events),
        "languages": Counter(row["language"] for row in events), "formats": Counter(row["format"] for row in events),
        "mean_tokens": fmean(row["tokens"] for row in events), "mean_loss": fmean(row["loss"] for row in events),
        "seconds": seconds, "groups_per_minute": 60 * len(events) / seconds}}


def reference_cache(config):
    descriptor = config.get("reference_cache")
    if not descriptor:
        return {}, frozenset()
    prior = read_json(ROOT / descriptor["configuration"])
    if any(prior.get(key) != config.get(key) for key in ("models", "catalog", "policy", "prompt_layout", "panels")):
        raise ValueError("The cached scores represent different inputs or reference weights")
    renderer = "tools/hill_numeric_suffix.py"
    if prior["implementations"][renderer] != config["implementations"][renderer]:
        raise ValueError("The cached numeric prompt renderer changed")
    for path, checksum in prior["inputs"].items():
        if path.startswith(".artifacts/releases/") and config["inputs"].get(path) != checksum:
            raise ValueError("The cached model runtime changed")
    arms = frozenset(name for name, adapter in config["adapters"].items() if prior["adapters"].get(name) == adapter)
    if not arms:
        raise ValueError("No identical reference adapters are available for the registered cache")
    return {row["id"]: row for row in rows(descriptor["trace"])}, arms


def compare(config, progress, catalog, prompt_builder, stop, started):
    training = rows(config["training"])
    training_probe = config.get("training_probe", False)
    if training_probe and (config["panels"] != [config["training"]] or
                           any(case["cohort"] != "training" for case in training)):
        raise ValueError("Training probes may only score the registered training partition")
    blocked = set() if training_probe else families(training)
    matched = {case["id"]: case for descriptor in config["panels"] for case in rows(descriptor)}
    model = load_models(progress, config)
    ids = token_ids(model)
    cache = SharedAdapterSuffix(model.model) if config.get("shared_prefix") else None
    archive, reused_arms = reference_cache(config)
    measured = []
    reused = Counter()
    verify_replay = config.get("verify_candidate_replay", False)
    for case_id in config["selection"]:
        if monotonic() >= stop:
            break
        case = matched[case_id]
        if families([case]) & blocked:
            raise ValueError("The registered scoring panel overlaps the numeric curriculum")
        paths = case["menus"][config["policy"]]
        if len(paths) != 200 or len(set(paths)) != 200:
            raise ValueError("Each paired prompt must present exactly 200 distinct classes")
        data = model.encode(prompt_builder(catalog, case["evidence"], case["language"], paths))
        old = archive.get(case_id)
        if old is not None and (old["paths"] != paths or old["expected"] != case["expected"]
                                or old["tokens"] != data["input_ids"].shape[1]):
            raise ValueError("Cached scores differ from the current product prompt")
        arms = {}
        captured = False
        with model.torch.inference_mode():
            for arm in config["adapters"]:
                if old is not None and arm in reused_arms:
                    result = {**old["arms"][arm], "reused": True}
                    reused[arm] += 1
                else:
                    model.model.set_adapter(arm)
                    start = monotonic()
                    if cache is None:
                        values = logits(model, data)
                    elif not captured:
                        with cache.capture():
                            values = logits(model, data)
                        captured = True
                    else:
                        values = cache.logits()
                        if verify_replay and arm == "candidate":
                            if not model.torch.equal(values, logits(model, data)):
                                raise ValueError("The expanded adapter differs under shared-prefix scoring")
                            verify_replay = False
                    model.torch.mps.synchronize()
                    result = selected_scores(model, values, ids, paths, monotonic() - start)
                native = result["free_option"]
                result["free_prediction"] = paths[native - 1] if native else None
                policy = config["decision"][arm]
                result["prediction"] = classify_numeric(paths, result["scores"], policy["sibling_margin"], policy["review_margin"])
                arms[arm] = result
        measured.append({"id": case_id, "group": case["group"], "expected": case["expected"], "cohort": case["cohort"],
                         "format": case["format"], "language": case["language"], "paths": paths, "arms": arms,
                         "tokens": data["input_ids"].shape[1], "possible_leaves": case.get("possible_leaves", [])})
        if len(measured) == 1 or len(measured) % 4 == 0:
            phase = "Profiled training difficulty for" if training_probe else "Compared numeric models on"
            update_current(phase=f"{phase} {len(measured)} new 200-route inputs", device="mps",
                           hill_metrics={"training cases" if training_probe else "paired cases": len(measured)})
    if not measured:
        raise TimeoutError("The fixed comparison completed no paired inputs")
    scores = {}
    for cohort in {row["cohort"] for row in measured}:
        records = [row for row in measured if row["cohort"] == cohort]
        scores[cohort] = {arm: summarize(records, arm) for arm in config["adapters"]}
    trace = persist(FOLDER / f"{config['id']}.jsonl.gz", measured)
    seconds = monotonic() - started
    return {"trace": trace, "scores": scores, "pairs": len(measured), "seconds": seconds,
            "training_probe": training_probe,
            "pairs_per_minute": 60 * len(measured) / seconds, "reused_scores": reused,
            "suggestion_scores": {arm: suggestion_metrics(measured, arm) for arm in config["adapters"]},
            "candidate_replay_verified": bool(config.get("verify_candidate_replay") and not verify_replay)}


def tree_article_last(catalog, evidence, language, paths):
    messages = tree_prompt(catalog, evidence, language, paths)
    article, serialized, heading, choices = messages[1]["content"].split("\n", 3)
    messages[1]["content"] = "\n".join((heading, choices, article, serialized))
    return messages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    started = monotonic()
    progress = read_json(PROGRESS)
    training = config["mode"] == "fit"
    stop = bounded_stop(started, config, progress, reserve=155 if training else 65)
    catalog = load_reference()[2]
    if catalog.version != config["catalog"]:
        raise ValueError("The registered catalog differs from the loaded reference")
    os.environ.setdefault("HF_MODULES_CACHE", str(ROOT / ".artifacts/ezbaseclassification/web-test/transformers-modules"))
    if sys.platform == "darwin":
        # Concurrent lazy safetensors reads can deadlock during model loading on macOS.
        os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
    builder = {"tree": tree_prompt, "article_last": tree_article_last,
               "previous": numeric_prompt}[config["prompt_layout"]]
    method = fit if training else compare
    result = method(config, progress, catalog, builder, stop, started)
    output = FOLDER / f"{config['id']}.json"
    write_json(output, {"catalog": catalog.version, **result})
    summary = {}
    if not training:
        summary = ({"training cases": result["pairs"], "training cases per minute": result["pairs_per_minute"]}
                   if result["training_probe"] else
                   {"paired cases": result["pairs"], "pairs per minute": result["pairs_per_minute"]})
    update_current(phase="Saved the 200-route numeric experiment", device="mps", **result, hill_metrics=summary,
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)})


if __name__ == "__main__":
    main()
