"""Verify that supervised contrasts retain their required alternatives."""

from random import Random
from types import SimpleNamespace
import unittest

from hill_fit import make_choices


class FitChoicesTest(unittest.TestCase):
    def setUp(self):
        self.group = "1/2/3"
        self.expected, self.distractor, self.other = (f"{self.group}/{i}" for i in range(1, 4))
        self.leaves = [self.expected, self.distractor, self.other]
        self.catalog = SimpleNamespace(
            nodes={leaf: {"nl-NL": title} for leaf, title in zip(self.leaves, ("Pomp", "Ventiel", "Slang"))},
            leaves=self.leaves,
        )
        self.row = {"expected": self.expected, "group": self.group, "evidence": "Pomp", "language": "nl-NL",
                    "possible_leaves": [], "required_distractors": [self.distractor]}
        self.families = {self.group: self.leaves}

    def choose(self, row):
        return make_choices(row, self.catalog, None, self.families, None, "A", Random(2),
                            menu_for=lambda _: [self.other], symbols="AB")

    def test_required_alternative_is_present_even_when_not_retrieved(self):
        self.assertEqual(self.choose(self.row), [self.expected, self.distractor])

    def test_expected_leaf_cannot_be_a_required_alternative(self):
        with self.assertRaises(ValueError):
            self.choose({**self.row, "required_distractors": [self.expected]})
