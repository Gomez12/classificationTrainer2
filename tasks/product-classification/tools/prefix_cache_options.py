"""Measure reuse of the fixed system-message prefix without changing the prompt."""

from copy import deepcopy
from string import ascii_uppercase
from time import perf_counter


class PrefixCacheOptions:
    def __init__(self, model):
        self.model = model
        self.system = None
        self.tokens = None
        self.cache = None
        self.last = None
        self.enabled = True

    def choose(self, conversation, count):
        self.last = {"route": "uncached", "prefix_tokens": 0}
        if not self.enabled or len(conversation) != 2 or conversation[0]["role"] != "system":
            return self.model.choose(conversation, count)
        torch = self.model.torch
        data = self.model.encode(conversation)
        system = conversation[0]["content"]
        if self.system != system:
            self.tokens = self.model.tokenizer.apply_chat_template(
                conversation[:1], tokenize=True, add_generation_prompt=False, enable_thinking=False,
                return_dict=True, return_tensors="pt",
            )["input_ids"].to(self.model.device)
            self.cache = None
            self.system = system
        ids = data["input_ids"]
        size = self.tokens.shape[-1]
        if (ids.shape[0] != 1 or not 32 <= size < ids.shape[-1]
                or not data["attention_mask"].all() or not torch.equal(ids[:, :size], self.tokens)):
            return self.model.choose(conversation, count)
        start = perf_counter()
        try:
            with torch.inference_mode():
                hit = self.cache is not None
                if not hit:
                    prefix = self.model.model(input_ids=self.tokens, use_cache=True, logits_to_keep=1)
                    self.cache = prefix.past_key_values
                working = deepcopy(self.cache)
                output = self.model.model(input_ids=ids[:, size:], past_key_values=working,
                                          use_cache=True, logits_to_keep=1)
                logits = output.logits[0, -1]
                letters = ascii_uppercase[:count] + "X"
                values = torch.stack([logits[self.model.tokens[letter]].max() for letter in letters]).tolist()
        except (AttributeError, RuntimeError, TypeError, ValueError) as error:
            self.cache = None
            self.enabled = False
            self.last = {"route": "fallback", "prefix_tokens": size, "cause": type(error).__name__}
        if not self.enabled:
            scores, _ = self.model.choose(conversation, count)
            return scores, perf_counter() - start
        self.last = {"route": "hit" if hit else "filled", "prefix_tokens": size, "total_tokens": ids.shape[-1]}
        return dict(zip(letters, values, strict=True)), perf_counter() - start
