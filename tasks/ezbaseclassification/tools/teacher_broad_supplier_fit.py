"""Continue an EZ-base LoRA checkpoint on a broad supplier-derived curriculum."""

import argparse
from collections import Counter, defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path
from itertools import zip_longest
from random import Random
from statistics import fmean
from time import perf_counter

from framework.methodology.state import ROOT, digest, read_json, write_json
from runtime.retrieval import ProductSearch
from teacher_shortlist_fit import training_rows as catalog_rows
from teacher_shortlist_prompt import ABSTAIN, CHOICES, Catalog, SemanticModel, json_prompt


def select_broad(rows, limit, reserved=()):
    """Balance sources, formats, languages and branches while preferring distinct families."""
    selected = []
    candidates = defaultdict(deque)
    seen = set(reserved)
    for row in sorted(rows, key=lambda item: item["id"]):
        key = (row["source"], row["format"], row["language"], row["family"].split("/")[0])
        candidates[key].append(row)

    diversity = Counter()
    while candidates and len(selected) < limit:
        key = min(candidates, key=lambda group: (
            sum(diversity[index, item] for index, item in enumerate(group)), group))
        row = candidates[key].popleft()
        if not candidates[key]:
            del candidates[key]
        if row["family"] not in seen:
            selected.append(row)
            seen.add(row["family"])
            diversity.update(enumerate(key))
    return selected


def curriculum(config, catalog):
    source = read_json(ROOT / config["intake"])["candidates"]
    holdout = read_json(ROOT / config["holdout"])
    excluded = read_json(ROOT / config["exclusions"])
    blocked_families = set(excluded["family_ids"]) | set(holdout["reserved_families"])
    blocked_leaves = set(excluded["blocked_leaves"])
    pool = [row for row in source if row["id"] not in holdout["excluded_candidate_ids"]
            and row["family"] not in blocked_families
            and row["source_leaf"] not in blocked_leaves]
    examples = select_broad(pool, config["max_groups"])
    allowed = [leaf for leaf in catalog.leaves if leaf not in blocked_leaves
               and leaf.rsplit("/", 1)[0] not in blocked_families]
    allowed_set = set(allowed)
    siblings = defaultdict(list)
    for leaf in allowed:
        siblings[leaf.rsplit("/", 1)[0]].append(leaf)
    retrieval = ProductSearch(catalog)
    rng = Random(config["seed"])
    positions = list(range(8))
    output = []
    for ordinal, example in enumerate(examples):
        leaf = example["source_leaf"]
        if leaf not in allowed_set:
            raise ValueError("Protected or missing training target")
        locale = example["language"]
        physical_evidence = example["evidence"][:1000]
        description = catalog.nodes[leaf][locale]
        other_choices = []
        seen = {description}
        ranked = [path for path, _ in retrieval.retrieve(physical_evidence, 80, locale)]
        for item in dict.fromkeys([*ranked[:8], *siblings[example["family"]], *ranked[8:],
                                   *rng.sample(allowed, min(32, len(allowed)))]):
            if item == leaf or item not in allowed_set:
                continue
            caption = catalog.nodes[item][locale]
            if caption not in seen:
                seen.add(caption)
                other_choices.append(item)
                if len(other_choices) == 8:
                    break
        if len(other_choices) != 8:
            raise ValueError("Shortlist lacks independently valid distractors")
        rng.shuffle(other_choices)
        review = ordinal % config["review_every"] == config["review_every"] - 1
        if review:
            target = ABSTAIN
            menu = other_choices
        else:
            if not positions:
                positions = list(range(8))
                rng.shuffle(positions)
            pos = positions.pop()
            menu = other_choices[:7]
            menu.insert(pos, leaf)
            target = CHOICES[pos]
        output.append({**example, "origin": "supplier", "evidence": physical_evidence, "menu": menu, "target": target})
    return output


def expand_with_catalog(rows, config, catalog, output):
    if not rows:
        raise ValueError("Input-derived training requires eligible supplier groups")
    intake = read_json(ROOT / config["intake"])
    exclusion_panel = output.with_name(output.stem + "-synthetic-exclusions.tsv")
    exclusions = read_json(ROOT / config["holdout"])
    excluded = {item["source_leaf"] for item in intake["candidates"]}
    excluded.update(exclusions["reserved_leaves"])
    exclusion_panel.write_text("expected\n" + "".join(f"{path}\n" for path in sorted(excluded)),
                              encoding="utf-8")
    settings = {**config, "updates": config["synthetic_groups"],
                "protected_panels": [*config["protected_panels"], exclusion_panel.relative_to(ROOT).as_posix()]}
    synthetic = []
    shapes = defaultdict(list)
    for row in rows:
        shapes[row["language"]].append(row["format"])
    for index, row in enumerate(catalog_rows(settings, catalog)):
        locale = row["language"]
        formats = shapes[locale] or [item["format"] for item in rows]
        fmt = formats[index % len(formats)]
        synthetic.append({**row, "id": f"catalog-synthetic-{index:04d}", "source": "catalog-shaped supplement",
                          "origin": "synthetic", "format": fmt})
    expanded = []
    for supplier, generated in zip_longest(rows, synthetic):
        if supplier:
            expanded.append(supplier)
        if generated:
            expanded.append(generated)
    return expanded


def batches(rows, batch_size, window_size):
    # Each window is mixed by branch and source. Sort within the window to limit padding.
    for start in range(0, len(rows), window_size):
        window = sorted(rows[start:start + window_size], key=lambda row: len(row["evidence"]))
        for offset in range(0, len(window), batch_size):
            yield window[offset:offset + batch_size]


def last_logits(model, rows, instructions, catalog):
    torch = model.torch
    conversations = [json_prompt(instructions, row["evidence"], catalog, row["menu"], row["language"]) for row in rows]
    sequences = [model.tokenizer.apply_chat_template(content, tokenize=True, add_generation_prompt=True,
                                                      enable_thinking=False, return_dict=True)["input_ids"]
                 for content in conversations]
    lengths = torch.tensor([len(seq) for seq in sequences], device=model.device)
    pad = model.tokenizer.pad_token_id
    if pad is None:
        pad = model.tokenizer.eos_token_id
    tokens = torch.tensor([seq + [pad] * (max(map(len, sequences)) - len(seq)) for seq in sequences],
                          device=model.device)
    attention = (torch.arange(tokens.size(1), device=model.device)[None, :] < lengths[:, None]).long()
    base = model.model.get_base_model()
    hidden = base.model(input_ids=tokens, attention_mask=attention, use_cache=False).last_hidden_state
    return base.lm_head(hidden[torch.arange(len(rows), device=model.device), lengths - 1]).float()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = read_json(parser.parse_args().config)
    for path, checksum in config["inputs"].items():
        if digest(ROOT / path) != checksum:
            raise ValueError(f"Experiment input changed: {path}")
    from peft import PeftModel

    started = perf_counter()
    deadline = datetime.fromisoformat(config["stop_at"])
    reference = config["models"][0]
    catalog = Catalog(ROOT / config["catalog"])
    rows = curriculum(config, catalog)
    if len(rows) < config["minimum_groups"]:
        raise ValueError(f"Only {len(rows)} eligible supplier groups survived the safeguards")
    output = ROOT / config["output"]
    rows = expand_with_catalog(rows, config, catalog, output)
    curriculum_path = output.with_name(output.stem + "-curriculum.json")
    write_json(curriculum_path, rows)
    for filename, checksum in config["initialize_adapter"]["files"].items():
        if digest(ROOT / config["initialize_adapter"]["path"] / filename) != checksum:
            raise ValueError(f"Starting checkpoint file changed: {filename}")
    model = SemanticModel(ROOT / reference["download_path"], reference, device="cuda")
    model.model = PeftModel.from_pretrained(model.model, ROOT / config["initialize_adapter"]["path"],
                                            is_trainable=True)
    model.model.train()
    torch = model.torch
    torch.manual_seed(config["seed"])
    trainable = [param for param in model.model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=config["learning_rate"])
    alphabet = CHOICES[:8] + ABSTAIN
    tokens = [model.tokens[letter] for letter in alphabet]
    standalone = [model.tokenizer.encode(letter, add_special_tokens=False)[0] for letter in alphabet]
    instructions = (ROOT / config["instructions"]).read_text(encoding="utf-8")
    train_seconds = perf_counter()
    trace, checkpoints, trained = [], [], []

    def checkpoint():
        step = len(trace)
        path = output.parent / f"{config['id']}-step-{step:04d}"
        model.model.save_pretrained(path)
        torch.save(optimizer.state_dict(), path / "optimizer.pt")
        checkpoints.append({"path": path.relative_to(ROOT).as_posix(), "steps": step,
                            "groups": len(trained),
                            "files": {item.name: digest(item) for item in sorted(path.iterdir()) if item.is_file()}})
        write_json(output, {"model": reference["id"], "steps": step, "checkpoints": checkpoints,
                            "curriculum": {"path": curriculum_path.relative_to(ROOT).as_posix(),
                                           "sha256": digest(curriculum_path)},
                            "trained_groups": len({row["id"] for row in trained}), "trace": trace,
                            "supplier_groups": len({row["id"] for row in trained if row["origin"] == "supplier"}),
                            "synthetic_groups": len({row["id"] for row in trained if row["origin"] == "synthetic"}),
                            "supplier_sources": sorted({row["source"] for row in trained if row["origin"] == "supplier"}),
                            "supplier_formats": sorted({row["format"] for row in trained if row["origin"] == "supplier"}),
                            "available_groups": len(rows), "trainable_parameters": sum(p.numel() for p in trainable),
                            "languages": dict(Counter(row["language"] for row in trained)),
                            "formats": dict(Counter(row["format"] for row in trained)),
                            "source_groups": dict(Counter(row["source"] for row in trained)),
                            "review_rows": sum(row["target"] == ABSTAIN for row in trained),
                            "branches": len({row["family"].split("/")[0] for row in trained}),
                            "families": len({row["family"] for row in trained}),
                            "seconds": perf_counter() - started,
                            "training_seconds": perf_counter() - train_seconds,
                            "peak_gpu_bytes": torch.cuda.max_memory_allocated()})
        print(f"Saved step {step}, {len(trained)} groups, mean recent loss {fmean(trace[-8:]):.4f}", flush=True)

    rng = Random(config["seed"])
    def epoch_batches():
        for epoch in range(config["epochs"]):
            order = list(rows)
            if epoch:
                rng.shuffle(order)
            yield from batches(order, config["batch_size"], config["window_size"])

    for batch in epoch_batches():
        if datetime.now(timezone.utc) >= deadline:
            break
        logits = last_logits(model, batch, instructions, catalog)
        restricted = torch.stack([logits[:, ids].amax(dim=-1) for ids in tokens], dim=-1)
        targets = [alphabet.index(row["target"]) for row in batch]
        target_indices = torch.tensor(targets, device="cuda")
        target_tokens = torch.tensor([standalone[index] for index in targets], device="cuda")
        loss = (torch.nn.functional.cross_entropy(restricted, target_indices)
                + 0.2 * torch.nn.functional.cross_entropy(logits, target_tokens))
        if not torch.isfinite(loss):
            raise ArithmeticError(f"Nonfinite training loss after {len(trace)} updates")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
        optimizer.step()
        trace.append(loss.item())
        trained.extend(batch)
        if len(trace) in config["checkpoint_steps"]:
            checkpoint()

    if trained and (not checkpoints or checkpoints[-1]["steps"] != len(trace)):
        checkpoint()
    if not checkpoints:
        raise TimeoutError("The session budget elapsed before the first update")


if __name__ == "__main__":
    main()
