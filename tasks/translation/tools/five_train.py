"""Train the pinned LFM3 adapter with logits only at supervised positions."""

from random import Random
from time import perf_counter

import torch
from torch.nn import functional as F

from experiment import ROOT, digest, prompt
from five_adapter import trainable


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


def fit(base, tokenizer, rows, stop, epochs, checkpoint, parent, batch_size, learning_rate, rank):
    model = trainable(base, parent, rank)
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    network = model.get_base_model()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=learning_rate)
    examples = encode_rows(tokenizer, rows)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    ids, labels, mask = batch_tensors(examples[:2], pad)
    with torch.no_grad():
        expected = model(input_ids=ids, labels=labels, attention_mask=mask, use_cache=False).loss
        observed = supervised_loss(network, ids, labels, mask)
        torch.testing.assert_close(expected, observed, atol=0.001, rtol=0.001)
    equivalence = float(abs(expected - observed))
    rng = Random(31)
    start = perf_counter()
    exposures, updates = 0, 0
    first_loss = last_loss = None
    for _ in range(epochs):
        rng.shuffle(examples)
        for block_start in range(0, len(examples), 256):
            block = sorted(examples[block_start:block_start + 256], key=lambda example: len(example[0]))
            batches = [block[i:i + batch_size] for i in range(0, len(block), batch_size)]
            rng.shuffle(batches)
            for batch in batches:
                if perf_counter() >= stop:
                    break
                ids, labels, mask = batch_tensors(batch, pad)
                optimizer.zero_grad(set_to_none=True)
                loss = supervised_loss(network, ids, labels, mask)
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite training loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                exposures += len(batch)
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
        "groups": len({row["group"] for row in rows}), "learning_rate": learning_rate, "seed": 31,
        "initial_adapter": parent.relative_to(ROOT).as_posix() if parent else None,
        "rank": model.peft_config["default"].r,
        "target_modules": sorted(model.peft_config["default"].target_modules),
        "trainable_parameters": sum(param.numel() for param in model.parameters() if param.requires_grad),
        "checkpoint": checkpoint.relative_to(ROOT).as_posix(),
        "files": {file.name: digest(file) for file in checkpoint.iterdir() if file.is_file()},
    }
