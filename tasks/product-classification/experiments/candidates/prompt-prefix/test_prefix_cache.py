"""Check that the optional prompt cache does not carry state between articles."""

from types import SimpleNamespace
from unittest import TestCase

import torch

from runtime.prefix_cache_options import PrefixCacheOptions


class ModelFixture:
    torch = torch
    device = "cpu"
    tokens = {"A": [0], "X": [1]}

    def __init__(self):
        self.tokenizer = SimpleNamespace(apply_chat_template=self.system_tokens)
        self.fail_cache = False
        self.fallback_calls = 0
        self.prefix_calls = 0

    @staticmethod
    def system_tokens(*args, **kwargs):
        return {"input_ids": torch.zeros((1, 40), dtype=torch.long)}

    def encode(self, conversation):
        tokens = self.system_tokens()["input_ids"]
        return {"input_ids": torch.cat((tokens, torch.tensor([[2, 3]])), dim=-1),
                "attention_mask": torch.ones(1, 42, dtype=torch.long)}

    def model(self, input_ids, *, past_key_values=None, **parameters):
        if self.fail_cache:
            raise RuntimeError("Unsupported test cache")
        if past_key_values is None:
            self.prefix_calls += 1
            return SimpleNamespace(past_key_values={"requests": 0})
        past_key_values["requests"] += 1
        return SimpleNamespace(logits=torch.tensor([[[float(past_key_values["requests"]), 0.0]]]))

    def choose(self, conversation, count):
        self.fallback_calls += 1
        return {"A": 1.0, "X": 0.0}, 0.0


def prompt(product, instructions="Use the verified options."):
    return [{"role": "system", "content": instructions}, {"role": "user", "content": product}]


class PrefixCacheTests(TestCase):
    def test_cache_is_reused_without_mutating_the_system_state(self):
        model = ModelFixture()
        cache = PrefixCacheOptions(model)
        self.assertEqual(cache.choose(prompt("First article"), 1)[0], {"A": 1, "X": 0})
        self.assertEqual(cache.last["route"], "filled")
        self.assertEqual(cache.choose(prompt("Different article"), 1)[0], {"A": 1, "X": 0})
        self.assertEqual(cache.last["route"], "hit")
        self.assertEqual(model.prefix_calls, 1)
        self.assertEqual(cache.cache, {"requests": 0})
        cache.choose(prompt("Another article", "Different instructions."), 1)
        self.assertEqual(model.prefix_calls, 2)

    def test_failed_optimization_falls_back_for_this_model(self):
        model = ModelFixture()
        model.fail_cache = True
        cache = PrefixCacheOptions(model)
        self.assertEqual(cache.choose(prompt("First article"), 1)[0], {"A": 1, "X": 0})
        self.assertEqual(cache.last["route"], "fallback")
        model.fail_cache = False
        self.assertEqual(cache.choose(prompt("Different article"), 1)[0], {"A": 1, "X": 0})
        self.assertEqual(model.fallback_calls, 2)
        self.assertEqual(model.prefix_calls, 0)
