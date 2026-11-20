"""Score the original catalog choices with numeric answer identifiers."""

import json
from time import perf_counter

from binary_options import token_ids


class NumericOptions:
    """Map scored digits back to the classifier's internal option identifiers."""

    def __init__(self, model):
        self.model = model
        self.digits = tuple(str(value) for value in range(1, 10))
        self.tokens = {value: token_ids(model.tokenizer, value) for value in self.digits}
        self.last = None

    def choose(self, conversation, count):
        self.last = None
        if count > len(self.digits):
            return self.model.choose(conversation, count)
        data = json.loads(conversation[-1]["content"])
        options = data["options"]
        if len(options) != count:
            raise ValueError("The numeric option count must match the original request")
        letters = [entry["option"] for entry in options]
        digits = self.digits[:count]
        for entry, digit in zip(options, digits, strict=True):
            entry["option"] = digit
        data_json = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c").replace(">", "\\u003e")
        instructions = conversation[0]["content"].replace("option letter", "option code")
        request = [{**conversation[0], "content": instructions}, *conversation[1:-1],
                   {**conversation[-1], "content": data_json}]
        encoded = self.model.encode(request)
        started = perf_counter()
        with self.model.torch.inference_mode():
            logits = self.model.model(**encoded, use_cache=False, logits_to_keep=1).logits[0, -1]
            groups = [self.tokens[digit] for digit in digits] + [self.model.tokens["X"]]
            values = self.model.torch.stack([logits[ids].max() for ids in groups]).tolist()
        self.last = dict(zip((*digits, "X"), values, strict=True))
        return dict(zip((*letters, "X"), values, strict=True)), perf_counter() - started
