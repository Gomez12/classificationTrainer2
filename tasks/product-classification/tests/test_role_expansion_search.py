"""Protect the fixed inference width of the experimental training search."""

from pathlib import Path
from random import Random
import sys
from types import SimpleNamespace
import unittest

TASK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK / "tools"))
from role_expansion_search import ROLE_REPLACEMENT_MODE, RoleExpansionSearch
from train import ranking_example


class RoleExpansionSearchTest(unittest.TestCase):
    def setUp(self):
        self.baseline = [(f"base{i}", float(20 - i)) for i in range(10)]
        self.role = [(f"role{i}", float(40 - i)) for i in range(18)]
        self.product = SimpleNamespace(evidence="test", language="en")

    def engine(self, training_tail=False):
        original = SimpleNamespace(retrieve_product=lambda product, limit: self.baseline[:limit])
        wrapper = object.__new__(RoleExpansionSearch)
        wrapper.mode = ROLE_REPLACEMENT_MODE
        wrapper.roles = SimpleNamespace(rank=lambda evidence, locale: self.role)
        return wrapper.attach(original, training_tail=training_tail)

    def test_replaces_candidates_without_shifting_reference_scores(self):
        expected = [(path, score) for (path, _), (_, score) in zip(self.role[:8], self.baseline[:8], strict=True)]
        self.assertEqual(self.engine().retrieve_product(self.product, 8), expected)
        self.assertEqual(self.engine(training_tail=True).retrieve_product(self.product, 8), expected)

    def test_wider_list_exists_only_for_withheld_training_cases(self):
        self.assertEqual(self.engine().retrieve_product(self.product, 16), self.baseline[:8])
        wider = self.engine(training_tail=True).retrieve_product(self.product, 16)
        self.assertEqual([path for path, _ in wider], [path for path, _ in self.role[:16]])
        self.assertEqual({score for _, score in wider}, {self.baseline[7][1]})

    def test_preserves_the_base_when_too_few_role_candidates_exist(self):
        self.role = self.role[:5]
        self.assertEqual(self.engine().retrieve_product(self.product, 8), self.baseline[:8])

    def test_matches_training_lists_with_only_the_exact_slot_replaced(self):
        candidate = self.role[3][0]
        catalog = SimpleNamespace(nodes={path: {"en": path} for path, _ in self.role})
        model = SimpleNamespace(tokens={code: [i] for i, code in enumerate("ABCDEFGHX")})
        knobs = {"hybrid_limit": 8, "fusion_lexical_weight": 1.0,
                 "fusion_abstain_bias_cap": 0.3, "fusion_abstain_bias_scale": 0.1}
        classifier = SimpleNamespace(config=knobs, catalog=catalog, model=model, search=None, instructions="")
        render = lambda _instruction, _evidence, _catalog, paths: paths.copy()
        initial, _, target, _, purpose, missing = ranking_example(
            classifier, self.product, {"expected": candidate}, self.engine(training_tail=True),
            Random(5), render, require_supported=True, prepare_pair=True,
        )
        self.assertEqual(purpose, "supported")
        self.assertEqual(initial[target], candidate)
        self.assertEqual(len(initial), 8)
        self.assertEqual(len(missing), 8)
        self.assertNotIn(candidate, missing)
        self.assertEqual([i for i, (a, b) in enumerate(zip(initial, missing)) if a != b], [target])


if __name__ == "__main__":
    unittest.main()
