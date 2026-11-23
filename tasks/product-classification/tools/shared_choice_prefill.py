"""Reuse the causally equivalent prefix of two single-product requests."""

from copy import deepcopy
from math import isfinite
from time import perf_counter


def shared_choice_scores(model, left, right, choices):
    """Return each request's selected token scores and end-to-end cache time."""
    started = perf_counter()
    torch = model.torch
    if any(data["input_ids"].shape[0] != 1 or not data["attention_mask"].all() for data in (left, right)):
        raise ValueError("Shared prefill requires two unpadded single-product requests")
    if not choices or any(not tokens for tokens in choices.values()):
        raise ValueError("Expected at least one scored token for each choice")
    first, second = left["input_ids"], right["input_ids"]
    limit = min(first.shape[-1], second.shape[-1]) - 1
    mismatch = (first[:, :limit] != second[:, :limit]).nonzero()
    shared = int(mismatch[0, 1]) if mismatch.numel() else limit
    if shared < 32:
        raise ValueError("Too few common tokens for shared prefill")
    with torch.inference_mode():
        prefix = model.model(input_ids=first[:, :shared], use_cache=True, logits_to_keep=1)
        branch = deepcopy(prefix.past_key_values)
        responses = []
        for data, state in ((first, branch), (second, prefix.past_key_values)):
            output = model.model(input_ids=data[:, shared:], past_key_values=state, use_cache=True, logits_to_keep=1)
            logits = output.logits[0, -1]
            values = torch.stack([logits[tokens].max() for tokens in choices.values()]).tolist()
            if not all(isfinite(value) for value in values):
                raise ValueError("Shared prefill returned a non-finite choice score")
            responses.append(dict(zip(choices, values, strict=True)))
    return responses, perf_counter() - started, shared
