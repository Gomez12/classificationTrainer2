"""Evaluate beam search with a preference for unchanged critical values."""

from collections import Counter
from difflib import SequenceMatcher
import re

from experiment import critical, normalize, prompt, torch


NUMBER = re.compile(r"\d+(?:[.,]\d+)?")


def comparable_tokens(text):
    return Counter(
        token.replace(",", ".") if NUMBER.fullmatch(token) else token
        for token in critical(text).elements()
    )


@torch.inference_mode()
def evaluate_beam(model, tokenizer, rows, max_tokens):
    results = []
    for row in rows:
        tokens = tokenizer(prompt(tokenizer, row), add_special_tokens=False, return_tensors="pt").to("cuda")
        output = model.generate(
            **tokens, max_new_tokens=max_tokens, do_sample=False, use_cache=True,
            num_beams=3, num_return_sequences=3, early_stopping=True, pad_token_id=tokenizer.eos_token_id,
        )
        candidates = tokenizer.batch_decode(output[:, tokens.input_ids.shape[-1]:], skip_special_tokens=True)
        candidates = [value.strip() for value in candidates]
        if not any(candidates):
            best, selected = 0, ""
        else:
            required = comparable_tokens(row["text"])
            best = next((i for i, value in enumerate(candidates) if value and comparable_tokens(value) == required),
                        next(i for i, value in enumerate(candidates) if value))
            selected = candidates[best]
        actual, expected = normalize(selected), normalize(row["reference"])
        results.append({
            **row, "translation": selected, "exact": actual == expected,
            "character_similarity": SequenceMatcher(None, expected, actual, autojunk=False).ratio(),
            "critical_preserved": critical(selected) == critical(row["text"]),
            "beam_selected": best, "beam_candidates": candidates,
        })
    return results
