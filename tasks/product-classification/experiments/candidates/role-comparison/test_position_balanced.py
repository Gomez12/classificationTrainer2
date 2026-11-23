"""Regression tests for a category comparison under reversed answer codes."""

import unittest

from runtime.position_balanced import pair_choice


class PositionComparisonTest(unittest.TestCase):
    def test_preference_for_the_first_position_cannot_replace_a_category(self):
        scores = {"A": 5, "B": 0, "X": -1}
        self.assertEqual(pair_choice(scores, scores, 1.0), (False, 0.0))

    def test_supported_alternative_can_win_under_both_aligned_scores(self):
        first = {"A": 5, "B": 4, "X": 0}
        reverse = {"A": 9, "B": 5, "X": 0}
        self.assertEqual(pair_choice(first, reverse, 1.0), (True, 1.5))

    def test_review_score_blocks_a_replacement(self):
        first = {"A": 1, "B": 5, "X": 6}
        reverse = {"A": 5, "B": 1, "X": 6}
        self.assertEqual(pair_choice(first, reverse, 1.0), (False, -1.0))


if __name__ == "__main__":
    unittest.main()
