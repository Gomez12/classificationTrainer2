"""Train the pinned LFM3 adapter with logits only at supervised positions."""

from collections import Counter
from random import Random
from time import perf_counter

import torch
from torch.nn import functional as F

from experiment import ROOT, digest, prompt
from five_adapter import trainable
from five_preference_loss import loss_with_preferences


def encode_rows(tokenizer, rows):
    examples = []
    for start in range(0, len(rows), 256):
        group = rows[start:start + 256]
        prefixes = tokenizer([prompt(tokenizer, row) for row in group], add_special_tokens=False).input_ids
        translations = tokenizer([row["reference"] for row in group], add_special_tokens=False).input_ids
        for prefix, response in zip(prefixes, translations, strict=True):
            labels = response + [tokenizer.eos_token_id]
            examples.append((prefix + labels, [-100] * len(prefix) + labels))
    return examples


def batch_tensors(examples, pad):
    width = max(len(source) for source, _ in examples)
    input_ids = torch.tensor([source + [pad] * (width - len(source)) for source, _ in examples], device="cuda")
    labels = torch.tensor([target + [-100] * (width - len(target)) for _, target in examples], device="cuda")
    lengths = torch.tensor([len(source) for source, _ in examples], device="cuda")
    mask = torch.arange(width, device="cuda") < lengths[:, None]
    return input_ids, labels, mask


def supervised_loss(base, input_ids, labels, mask):
    hidden = base.model(input_ids=input_ids, attention_mask=mask, use_cache=False).last_hidden_state
    target = labels[:, 1:]
    selected = target != -100
    logits = base.lm_head(hidden[:, :-1][selected]).float()
    return F.cross_entropy(logits, target[selected])


def fit(base, tokenizer, rows, stop, epochs, checkpoint, parent, batch_size, learning_rate, rank,
        preference_weight, amp_adapters, seed):
    model = trainable(base, parent, rank)
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    network = model.get_base_model()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=learning_rate)
    positives = encode_rows(tokenizer, rows)
    negative_rows = [(index, {**row, "reference": row["negative_reference"]}) for index, row in enumerate(rows)
                     if row.get("negative_reference")]
    negative_encodings = encode_rows(tokenizer, [row for _, row in negative_rows])
    negatives = {index: sequence for (index, _), sequence in zip(negative_rows, negative_encodings, strict=True)}
    examples = [
        (positive, negatives.get(index), row["group"], f'{row["sourcelanguage"]}-{row["targetlanguage"]}')
        for index, (positive, row) in enumerate(zip(positives, rows, strict=True))
    ]
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    ids, labels, mask = batch_tensors(positives[:2], pad)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp_adapters):
        expected = model(input_ids=ids, labels=labels, attention_mask=mask, use_cache=False).loss
        observed = supervised_loss(network, ids, labels, mask)
        torch.testing.assert_close(expected, observed, atol=0.001, rtol=0.001)
    equivalence = float(abs(expected - observed))
    rng = Random(seed)
    start = perf_counter()
    exposures, updates, preference_exposures = 0, 0, 0
    observed_groups = set()
    observed_directions = Counter()
    first_loss = last_loss = None
    for _ in range(epochs):
        rng.shuffle(examples)
        for block_start in range(0, len(examples), 256):
            block = sorted(examples[block_start:block_start + 256], key=sequence_width)
            batches = [block[i:i + batch_size] for i in range(0, len(block), batch_size)]
            rng.shuffle(batches)
            for batch in batches:
                if perf_counter() >= stop:
                    break
                preferred = [positive for positive, _, _, _ in batch]
                paired, rejected = [], []
                for index, (_, negative, _, _) in enumerate(batch):
                    if negative is not None:
                        paired.append(index)
                        rejected.append(negative)
                ids, labels, mask = batch_tensors(preferred + rejected, pad)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp_adapters):
                    loss = (
                        loss_with_preferences(network, ids, labels, mask, len(preferred), paired, preference_weight)
                        if paired else supervised_loss(network, ids, labels, mask)
                    )
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite training loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                observed_groups.update(group for _, _, group, _ in batch)
                observed_directions.update(direction for _, _, _, direction in batch)
                exposures += len(batch)
                preference_exposures += len(paired)
                updates += 1
                last_loss = loss.item()
                if first_loss is None:
                    first_loss = last_loss
                if updates % 20 == 0:
                    print(f"Update {updates}, {exposures} exposures, loss {last_loss:.3f}", flush=True)
            if perf_counter() >= stop:
                break
        if perf_counter() >= stop:
            break
    if not updates:
        raise RuntimeError("No training steps fit the run budget")
    duration = perf_counter() - start
    model.save_pretrained(checkpoint)
    return model.eval(), {
        "updates": updates, "exposures": exposures, "seconds_training": duration,
        "exposures_per_second": exposures / duration, "batch_size": batch_size, "epochs_requested": epochs,
        "loss_equivalence_delta": equivalence, "first_loss": first_loss, "last_loss": last_loss,
        "groups": len({row["group"] for row in rows}), "observed_groups": len(observed_groups),
        "exposures_by_direction": dict(observed_directions), "learning_rate": learning_rate, "seed": seed,
        "initial_adapter": parent.relative_to(ROOT).as_posix() if parent else None,
        "rank": model.peft_config["default"].r,
        "target_modules": sorted(model.peft_config["default"].target_modules),
        "trainable_parameters": sum(param.numel() for param in model.parameters() if param.requires_grad),
        "preference_exposures": preference_exposures,
        "preference_weight": preference_weight if negative_rows else None,
        "amp_adapters": amp_adapters,
        "checkpoint": checkpoint.relative_to(ROOT).as_posix(),
        "files": {file.name: digest(file) for file in checkpoint.iterdir() if file.is_file()},
    }


def sequence_width(example):
    positive, negative, _, _ = example
    return max(len(positive[0]), len(negative[0]) if negative else 0)
