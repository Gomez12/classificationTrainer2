"""Compare two official categories using the same model in both answer orders."""

from math import isfinite
from statistics import fmean
from time import perf_counter


def answer_prefix_scorer(model, prefix):
    """Score the single continuations of a completed assistant answer prefix."""
    letters = "ABX"
    continuations = [model.tokenizer.encode(f" {letter}", add_special_tokens=False) for letter in letters]
    if any(len(tokens) != 1 for tokens in continuations):
        raise ValueError("The pinned tokenizer must encode all three continuations as single tokens")
    indices = [tokens[0] for tokens in continuations]

    def score(conversation, count):
        if count != 2:
            raise ValueError("This controlled answer prefix supports exactly two choices")
        request = [*conversation, {"role": "assistant", "content": prefix}]
        encoded = model.tokenizer.apply_chat_template(
            request, tokenize=True, continue_final_message=True, enable_thinking=False,
            return_dict=True, return_tensors="pt",
        ).to(model.device)
        started = perf_counter()
        with model.torch.inference_mode():
            logits = model.model(**encoded, use_cache=False, logits_to_keep=1).logits[0, -1]
            values = logits[indices].tolist()
        if not all(isfinite(value) for value in values):
            raise ValueError("Non-finite paired decision scores")
        return dict(zip(letters, values, strict=True)), perf_counter() - started

    return score


def aligned_scores(first, reverse):
    return (
        fmean((first["A"], reverse["B"])),
        fmean((first["B"], reverse["A"])),
        fmean((first["X"], reverse["X"])),
    )


def pair_choice(first, reverse, minimum):
    original, alternative, review = aligned_scores(first, reverse)
    difference = alternative - max(original, review)
    return difference >= minimum, difference
