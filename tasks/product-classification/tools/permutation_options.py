"""Measure and average LFM3 scores under two orders of the same options."""

import json
from string import ascii_uppercase


class PermutationOptions:
    def __init__(self, model):
        self.model = model
        self.last = None

    def choose(self, conversation, count):
        source = json.loads(conversation[-1]["content"])
        options = source["options"]
        letters = ascii_uppercase[:count]
        if [entry["option"] for entry in options] != list(letters):
            raise ValueError("Option labels do not match the order sent to LFM3")
        first, first_time = self.model.choose(conversation, count)
        source["options"] = [{**entry, "option": letter} for letter, entry in zip(letters, reversed(options))]
        alternate = json.dumps(source, ensure_ascii=False).replace("<", "\\u003c").replace(">", "\\u003e")
        reverse, reverse_time = self.model.choose([*conversation[:-1], {**conversation[-1], "content": alternate}], count)
        mapped = {letter: reverse[other] for letter, other in zip(letters, reversed(letters))} | {"X": reverse["X"]}
        self.last = {"first_choice": max(first, key=first.get), "reverse_choice": max(mapped, key=mapped.get)}
        return {letter: (first[letter] + mapped[letter]) / 2 for letter in first}, first_time + reverse_time
