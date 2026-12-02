"""Measure left-padded CUDA decoding against the sequential evaluation path."""

from difflib import SequenceMatcher
from time import perf_counter

from experiment import critical, evaluate, normalize, prompt, torch


@torch.inference_mode()
def batch_decode(model, tokenizer, rows, batch_size, max_tokens):
    previous_padding = tokenizer.padding_side
    previous_pad = tokenizer.pad_token
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    output = []
    try:
        for start in range(0, len(rows), batch_size):
            group = rows[start:start + batch_size]
            tokens = tokenizer([prompt(tokenizer, row) for row in group],
                               add_special_tokens=False, padding=True, return_tensors="pt").to("cuda")
            generated = model.generate(**tokens, max_new_tokens=max_tokens, do_sample=False, use_cache=True,
                                       pad_token_id=tokenizer.pad_token_id)
            for row, response in zip(group, tokenizer.batch_decode(generated[:, tokens.input_ids.shape[1]:],
                                                                  skip_special_tokens=True), strict=True):
                translation = response.strip()
                target, actual = normalize(row["reference"]), normalize(translation)
                output.append({**row, "translation": translation, "exact": actual == target,
                               "character_similarity": SequenceMatcher(None, target, actual, autojunk=False).ratio(),
                               "critical_preserved": critical(row["text"]) == critical(translation)})
    finally:
        tokenizer.padding_side = previous_padding
        tokenizer.pad_token = previous_pad
    return output


def compare(model, tokenizer, rows, batch_size, max_tokens):
    torch.cuda.synchronize()
    start = perf_counter()
    sequential = evaluate(model, tokenizer, rows, max_new_tokens=max_tokens)
    torch.cuda.synchronize()
    sequential_seconds = perf_counter() - start
    start = perf_counter()
    batched = batch_decode(model, tokenizer, rows, batch_size, max_tokens)
    torch.cuda.synchronize()
    batched_seconds = perf_counter() - start
    return {"sequential": sequential, "batched": batched}, {
        "requests": len(rows), "batch_size": batch_size, "sequential_seconds": sequential_seconds,
        "batched_seconds": batched_seconds,
        "identical": sum(a["translation"] == b["translation"] for a, b in zip(sequential, batched, strict=True)),
    }
