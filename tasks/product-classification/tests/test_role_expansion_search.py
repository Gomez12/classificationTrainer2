"""Protect the fixed inference width of the experimental training search."""

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

TASK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK / "tools"))
from role_expansion_search import ROLE_REPLACEMENT_MODE, RoleExpansionSearch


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


if __name__ == "__main__":
    unittest.main()
