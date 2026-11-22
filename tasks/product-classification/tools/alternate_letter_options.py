"""Probe the same ordered catalog choices without the ninth answer token I."""

import json
from string import ascii_uppercase


class AlternateLetterOptions:
    def __init__(self, model):
        self.model = model
        self.last = None

    def choose(self, conversation, count):
        self.last = None
        if count != 10:
            return self.model.choose(conversation, count)
        request = conversation[-1]
        payload = json.loads(request["content"])
        options = payload["options"]
        original = ascii_uppercase[:count]
        if [option["option"] for option in options] != list(original):
            raise ValueError("The expanded shortlist must use its original ordered choices")
        codes = "ABCDEFGHKJ"
        for option, code in zip(options, codes, strict=True):
            option["option"] = code
        value = json.dumps(payload, ensure_ascii=False).replace("<", "\\u003c").replace(">", "\\u003e")
        scores, seconds = self.model.choose([*conversation[:-1], {**request, "content": value}], 11)
        mapped = {letter: scores[code] for letter, code in zip(original, codes, strict=True)}
        mapped["X"] = scores["X"]
        self.last = {"mapped_winner": max(mapped, key=mapped.get), "excluded_i_score": scores["I"]}
        return mapped, seconds
