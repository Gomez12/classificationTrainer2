"""Measure an option-specific LFM3 preference using a blank article prompt."""

import json
from math import isfinite
from statistics import median


class ConditionalChoicePrior:
    def __init__(self, model, strength):
        if type(strength) not in (int, float) or not 0 < strength <= 1:
            raise ValueError("Expected a finite positive choice correction up to one")
        self.model = model
        self.strength = strength
        self.last = None

    def choose(self, conversation, count):
        raw, duration = self.model.choose(conversation, count)
        self.last = None
        if count < 2:
            return raw, duration
        message = conversation[-1]
        payload = json.loads(message["content"])
        if not isinstance(payload.get("product"), str) or len(payload.get("options", ())) != count:
            raise ValueError("Expected the original JSON article and option prompt")
        payload["product"] = "Product evidence unavailable."
        body = json.dumps(payload, ensure_ascii=False).replace("<", "\\u003c").replace(">", "\\u003e")
        blank = [*conversation[:-1], {**message, "content": body}]
        null, null_duration = self.model.choose(blank, count)
        if null.keys() != raw.keys() or not all(isfinite(value) for value in null.values()):
            raise ValueError("Invalid neutral-context option scores")
        center = median(value for letter, value in null.items() if letter != "X")
        offsets = {letter: max(-1.5, min(1.5, value - center))
                   for letter, value in null.items() if letter != "X"}
        revised = {letter: value - self.strength * offsets.get(letter, 0.0) for letter, value in raw.items()}
        self.last = {"original_raw_winner": max(raw, key=raw.get), "blank_winner": max(null, key=null.get),
                     "corrected_raw_winner": max(revised, key=revised.get), "offsets": offsets,
                     "blank_seconds": null_duration}
        return revised, duration + null_duration
