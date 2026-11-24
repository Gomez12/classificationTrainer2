"""Fit a resumable choice adapter from the source-shaped training split only."""

import argparse
from collections import Counter, defaultdict, deque
from hashlib import sha256
from pathlib import Path
from random import Random
import re
from resource import RUSAGE_SELF, getrusage
from statistics import fmean
from time import monotonic

from baseline import LETTERS, PROMPT
from breadth_retrieval import WeightedIndex, normalized_rows, query_weights
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_evaluate import verify_checkpoint
from hill_model import OPTION_SYMBOLS, assert_inputs, bounded_stop, conversation, load_components, option_token_ids
from hill_training_schedule import actual_breadth, breadth_order, is_native
from teacher import FOLDER, PROGRESS, update_current


def branch(row):
    return row["group"].partition("/")[0]


def training_order(rows, seed, excluded, blocked, limit):
    """Scan the full curriculum, then schedule across independent branches and data shapes."""
    representatives = {}
    groups = set()
    counts = Counter()
    for row in rows:
        if row["group"] in blocked:
            raise ValueError("Protected family present in the normalized training curriculum")
        groups.add(row["group"])
        counts["pool_rows"] += 1
        if row["group"] in excluded:
            continue
        control = not row["expected"]
        key = (row["group"], row["fixture_language"], row["format"], control)
        priority = sha256(f"{seed}|{row['id']}".encode()).digest()
        if key not in representatives or priority < representatives[key][0]:
            representatives[key] = (priority, row)
    cells = defaultdict(deque)
    for priority, row in sorted(representatives.values(), key=lambda item: item[0]):
        cells[(branch(row), row["fixture_language"], row["format"], not row["expected"])].append((priority, row))
    selected = set()
    exposure = Counter()
    schedule = []
    while cells and len(schedule) < limit:
        for cell in tuple(cells):
            while cells[cell] and cells[cell][0][1]["group"] in selected:
                cells[cell].popleft()
            if not cells[cell]:
                del cells[cell]
        if not cells:
            break

        def rank(cell):
            root, language, format_name, control = cell
            load = (exposure["branch", root] + exposure["language", language] / 3
                    + exposure["format", format_name] / 3 + exposure["control", control] / (1 if control else 5))
            return load, cells[cell][0][0]

        cell = min(cells, key=rank)
        _, row = cells[cell].popleft()
        schedule.append(row)
        selected.add(row["group"])
        exposure.update(zip(("branch", "language", "format", "control"), cell))
    return schedule, {**counts, "pool_families": len(groups), "previously_exposed_families": len(groups & excluded),
                      "active_cells": len(cells), "planned_families": len(schedule)}


def make_choices(row, catalog, index, family_index, tokenize, target, rng, *, menu_for=None, symbols=LETTERS):
    evidence = row["evidence"]
    ranked = menu_for(row) if menu_for else index.weighted(query_weights(evidence, tokenize), row["language"])
    expected = row["expected"]
    candidates = row["possible_leaves"] if not expected else []
    forbidden = {text.casefold() for text in catalog.nodes[expected].values()} if expected else set()

    def is_distractor(leaf):
        return leaf != expected and forbidden.isdisjoint(text.casefold() for text in catalog.nodes[leaf].values())

    required = list(row.get("required_distractors", ()))
    if any(leaf not in catalog.nodes or leaf.rpartition("/")[0] != row["group"] or not is_distractor(leaf)
           for leaf in required):
        raise ValueError("A required distractor is not a distinct leaf in the training family")
    candidates = list(dict.fromkeys(candidates + required))
    siblings = [leaf for leaf in family_index[row["group"]] if is_distractor(leaf)]
    ranked = [leaf for leaf in ranked if is_distractor(leaf)]
    rng.shuffle(siblings)
    width = len(symbols)
    needed = width if target == "X" else width - 1
    menu = list(dict.fromkeys(candidates + siblings[:2] + ranked + siblings))[:needed]
    if len(menu) < needed:
        remaining = [leaf for leaf in catalog.leaves if leaf not in menu and is_distractor(leaf)]
        menu.extend(rng.sample(remaining, needed - len(menu)))
    rng.shuffle(menu)
    if target != "X":
        menu.insert(symbols.index(target), expected)
    if (len(set(menu)) != width or any(leaf not in menu for leaf in candidates)
            or (target == "X" and expected in menu)):
        raise ValueError("Invalid adapter training options")
    return menu


def candidate_builder(style, catalog, exact_index, terms, evidence_terms):
    if style == "weighted":
        return None
    if style not in {"fused_eight", "fused_twelve"}:
        raise ValueError(f"Unknown fit candidate style: {style}")

    from hill_multiview_menus import candidate_menus
    from hill_panels import menu_views
    from runtime.retrieval import ProductSearch
    from runtime.role_retrieval import RoleRetrieval, product_fields

    lexical = ProductSearch(catalog)
    roles = RoleRetrieval(catalog, lexical, "role_chars")

    def build(row):
        frozen = menu_views(exact_index, row, terms, evidence_terms)
        return candidate_menus(row, frozen, lexical, roles, product_fields)[style]

    return build


def withhold_expected_option(row, seed, fraction):
    if not row["expected"] or not fraction:
        return False
    value = sha256(f"{seed}|missing-option|{row['id']}".encode()).digest()[:8]
    return int.from_bytes(value, "big") < fraction * (1 << 64)


def selected_logits(model, adapted, encoded):
    if len(encoded) == 1:
        return adapted(**encoded[0], use_cache=False, logits_to_keep=1).logits[:, -1]

    torch = model.torch
    lengths = [unit["input_ids"].size(1) for unit in encoded]
    tokens = encoded[0]["input_ids"].new_full(
        (len(encoded), max(lengths)), model.tokenizer.pad_token_id or model.tokenizer.eos_token_id)
    attention = torch.zeros_like(tokens)
    for column, (unit, length) in enumerate(zip(encoded, lengths)):
        tokens[column, :length] = unit["input_ids"][0]
        attention[column, :length] = unit["attention_mask"][0]
    core = adapted.get_base_model()
    hidden = core.model(input_ids=tokens, attention_mask=attention, use_cache=False).last_hidden_state
    last_tokens = torch.tensor(lengths, device=model.device) - 1
    return core.lm_head(hidden[torch.arange(len(encoded), device=model.device), last_tokens])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    entry = monotonic()
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    missing_option_fraction = config.get("missing_option_fraction", 0)
    if not 0 <= missing_option_fraction < 1:
        raise ValueError("The missing-option training fraction must be in [0, 1)")
    width = config.get("menu_width", 8)
    if not 2 <= width <= len(OPTION_SYMBOLS):
        raise ValueError("The fit width is outside the supported option symbols")
    symbols = OPTION_SYMBOLS[:width]
    progress = read_json(PROGRESS)
    stop = bounded_stop(entry, config, progress, reserve=45)
    source = config["training"]
    blocked = set()
    for protected in config["protected"]:
        manifest = read_json(ROOT / protected)
        blocked.update(manifest["family_ids"] if "family_ids" in manifest else manifest["reserved_families"])
    restored = config.get("resume")
    initializer = config.get("initialize_adapter")
    if restored and initializer:
        raise ValueError("Choose either optimizer continuation or adapter initialization")
    inherited = restored or initializer
    prior = {}
    if inherited:
        directory = verify_checkpoint(inherited)
        prior = read_json(directory / "training.json")
        if prior["model_revision"] != progress["model"]["revision"]:
            raise ValueError("The inherited adapter uses a different base model revision")
        previous_settings = prior["config"]
        if restored and prior["training_sha256"] != source["sha256"]:
            parent = previous_settings["training"]
            extension = config.get("curriculum_extension")
            if not extension:
                raise ValueError("The resumed training curriculum changed without a manifest")
            registered = read_json(ROOT / extension)
            if (registered["parent_normalized"] != parent or parent["sha256"] != prior["training_sha256"]
                    or any(registered[key] != source[key] for key in ("path", "sha256", "records"))):
                raise ValueError("The new curriculum does not identify the checkpoint's exact training parent")
        expected_settings = ("rank", "attention_layers", "learning_rate") if restored else ("rank", "attention_layers")
        for setting in expected_settings:
            if config[setting] != previous_settings[setting]:
                raise ValueError(f"Resumed adapter geometry or curriculum changed: {setting}")
    excluded = {row["group"] for row in prior.get("events", [])}
    if initializer and excluded & blocked:
        raise ValueError("The initialized adapter has seen protected evaluation families")
    breadth = config.get("training_order") == "catalog_breadth"
    source_rows = normalized_rows(source)
    if breadth:
        schedule, pool = breadth_order(source_rows, config["seed"], prior.get("events", []), blocked,
                                       config["target_examples"], config["review_fraction"], config.get("native_fraction"))
    else:
        schedule, pool = training_order(source_rows, config["seed"], excluded, blocked, config["target_examples"])
    if pool["pool_rows"] != source["records"] or not schedule:
        raise ValueError("The registered full curriculum could not supply the bounded schedule")
    update_current(phase=f"Selected {len(schedule)} training examples from {pool['pool_rows']:,} eligible examples",
                   training=pool)

    catalog, product_type, model = load_components(progress)
    from peft import LoraConfig, PeftModel, get_peft_model
    from runtime.catalog import terms
    from runtime.retrieval import evidence_terms

    torch = model.torch
    if model.device != "mps":
        raise RuntimeError("This bounded fit uses the local Metal device")
    torch.manual_seed(config["seed"])
    layers = config["attention_layers"]
    target_modules = r".*layers\.(?:" + "|".join(map(str, layers)) + r")\.self_attn\.(q_proj|v_proj)"
    if sum(bool(re.fullmatch(target_modules, name)) for name, _ in model.model.named_modules()) != 2 * len(layers):
        raise ValueError("The pinned model attention targets changed")
    if inherited:
        adapted = PeftModel.from_pretrained(model.model, directory, is_trainable=True, local_files_only=True)
    else:
        rank = config["rank"]
        adapted = get_peft_model(model.model, LoraConfig(
            r=rank, lora_alpha=2 * rank, target_modules=target_modules, lora_dropout=0.0, task_type="CAUSAL_LM"))
    adapted.train()
    parameters = [parameter for parameter in adapted.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=config["learning_rate"])
    if restored:
        optimizer.load_state_dict(torch.load(directory / "optimizer.pt", weights_only=True, map_location="cpu"))
    instruction = PROMPT.read_text()
    index = WeightedIndex(catalog, terms)
    menu_for = candidate_builder(config.get("candidate_style", "weighted"), catalog, index, terms, evidence_terms)
    weighted_synthetic = config.get("weighted_synthetic_menus", False)
    family_index = defaultdict(list)
    for leaf in catalog.leaves:
        family_index[leaf.rpartition("/")[0]].append(leaf)

    letters = symbols + "X"
    rng = Random(config["seed"])
    cycle = "".join(rng.sample(list(symbols), width))
    token_ids = option_token_ids(model, letters)
    token_width = max(map(len, token_ids))
    option_indices = torch.tensor([ids + ids[:1] * (token_width - len(ids)) for ids in
                                  token_ids], device=model.device)
    original_events = prior.get("events", [])
    events, losses = [], []
    fit_progress = Counter()
    stage_seconds = Counter()
    checkpoints = {}
    positives = sum(bool(row.get("expected")) and row.get("answer") != "X" for row in original_events)
    offset = prior.get("optimizer_steps", 0) if restored else 0
    inherited_steps = (prior["optimizer_steps"] if initializer else prior.get("initialized_from_steps", 0))
    run_name = config["id"]
    started = monotonic()
    last_report = started

    def save_checkpoint():
        checkpoint_started = monotonic()
        step = offset + len(losses)
        path = FOLDER / f"{run_name}-step-{step:04d}"
        adapted.save_pretrained(path, safe_serialization=True)
        torch.save(optimizer.state_dict(), path / "optimizer.pt")
        write_json(path / "training.json", {"config": config, "model_revision": progress["model"]["revision"],
                   "training_sha256": source["sha256"], "optimizer_steps": step, "events": original_events + events,
                   "initialized_from_steps": inherited_steps, "run_losses": losses})
        checkpoints[str(step)] = {"path": path.relative_to(ROOT).as_posix(), "steps": step,
                                  "examples": len(original_events) + len(events),
                                  "files": {file.name: digest(file) for file in path.iterdir() if file.is_file()}}
        stage_seconds["checkpoint"] += monotonic() - checkpoint_started
        return checkpoints[str(step)]

    batch_size = config["batch_size"]
    for position in range(0, len(schedule), batch_size):
        if monotonic() >= stop:
            break
        preparation_started = monotonic()
        cohort = schedule[position:position + batch_size]
        encoded, records, targets = [], [], []
        for row in cohort:
            withheld = withhold_expected_option(row, config["seed"], missing_option_fraction)
            target = cycle[positives % len(cycle)] if row["expected"] and not withheld else "X"
            positives += target != "X"
            retrieve = None if weighted_synthetic and not is_native(row) else menu_for
            menu = make_choices(row, catalog, index, family_index, evidence_terms, target, rng,
                                menu_for=retrieve, symbols=symbols)
            encoded.append(model.encode(conversation(row, menu, instruction, product_type, catalog, symbols=symbols)))
            targets.append(letters.index(target))
            records.append({key: row[key] for key in ("id", "group", "expected", "format", "fixture_language")}
                           | {"answer": target, "options": menu, "tokens": encoded[-1]["input_ids"].size(1),
                              "training_variant": row.get("training_variant", "source-shaped"),
                              "source": row.get("source", "Earlier source-shaped curriculum")})
            if withheld:
                records[-1]["training_variant"] = "missing expected option"
        update_started = monotonic()
        stage_seconds["prepare_evidence"] += update_started - preparation_started
        optimizer.zero_grad(set_to_none=True)
        logits = selected_logits(model, adapted, encoded)
        grouped = logits[:, option_indices.flatten()].reshape(-1, len(letters), token_width).amax(dim=-1).float()
        loss = torch.nn.functional.cross_entropy(grouped, torch.tensor(targets, device=model.device))
        if not torch.isfinite(loss):
            raise ArithmeticError("Non-finite model loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
        optimizer.step()
        losses.append(round(float(loss.detach()), 6))
        stage_seconds["model_update"] += monotonic() - update_started
        events.extend(records)
        for record in records:
            fit_progress.update([("root", branch(record)), ("format", record["format"]),
                                 ("language", record["fixture_language"]), ("answer", record["answer"]),
                                 ("variant", record["training_variant"])])
        checkpoint = save_checkpoint() if len(losses) % config["checkpoint_every"] == 0 else None
        if checkpoint or monotonic() - last_report >= 20:
            last_report = monotonic()
            coverage = actual_breadth(original_events, events) if breadth else {}
            update_current(phase=f"Fitted {len(events)} products in {len(losses)} optimizer updates",
                           training={**pool, "completed_updates": offset + len(losses),
                                     "examples_this_run": len(events), "latest_loss": losses[-1], **coverage},
                           checkpoints=checkpoints, device=model.device)
    if not events:
        raise TimeoutError("The fit did not finish an optimizer update")
    final_step = str(offset + len(losses))
    checkpoint = checkpoints.get(final_step) or save_checkpoint()
    total = monotonic() - started
    coverage = actual_breadth(original_events, events) if breadth else {}
    receipt = {"training": {**pool, **coverage, "examples_this_run": len(events), "examples_total": len(events) + len(original_events),
               "completed_updates": int(final_step), "updates_this_run": len(losses),
               "initialized_from_steps": inherited_steps,
               "trainable_parameters": sum(parameter.numel() for parameter in parameters),
               "first_updates_mean_loss": fmean(losses[:10]), "last_updates_mean_loss": fmean(losses[-10:]),
               "seconds": round(total, 3), "examples_per_minute": 60 * len(events) / total,
               "mean_prompt_tokens": fmean(row["tokens"] for row in events),
               "stage_seconds": {stage: round(seconds, 3) for stage, seconds in stage_seconds.items()},
               "rss_bytes": getrusage(RUSAGE_SELF).ru_maxrss},
               "coverage": {kind: {key: count for (dimension, key), count in fit_progress.items() if dimension == kind}
                            for kind in ("root", "format", "language", "answer", "variant")},
               "checkpoint": checkpoint, "checkpoints": checkpoints, "device": model.device}
    write_json(FOLDER / f"{run_name}.json", receipt)
    update_current(phase=f"Saved the fitted adapter after {int(final_step)} real optimizer updates", **receipt)


if __name__ == "__main__":
    main()
