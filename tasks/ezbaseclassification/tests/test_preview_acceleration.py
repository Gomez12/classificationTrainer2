"""Keep a preview scoring experiment separate from its confirmation evidence."""

import unittest

from hill_preview_acceleration import requires_single
from hill_preview_confirmation_join import check_cases


class PreviewAccelerationTests(unittest.TestCase):
    def test_grouped_scores_route_close_or_nonfinite_results_to_scalar(self):
        margins = {"first": 0.75, "later": 3.5}
        self.assertTrue(requires_single({"A": 1.0, "B": 0.24, "X": -2.0}, margins, 0.1))
        self.assertTrue(requires_single({"A": 0.9, "B": 1.0, "X": 1.04}, margins, 0.1))
        self.assertTrue(requires_single({"A": 1.0, "B": float("nan"), "X": 0.0}, margins, 0.1))
        self.assertFalse(requires_single({"A": 2.0, "B": 0.0, "X": -2.0}, margins, 0.1))

    def test_confirmation_requires_the_frozen_menu_and_one_outcome_per_article(self):
        row = {
            "id": "one", "group": "1/2/3", "expected": "1/2/3/4", "kind": "exact",
            "menu": ["1/2/3/4"], "format": "supplier-tsv", "fixture_language": "nl-NL",
        }
        check_cases([row], [{**row, "prediction": row["expected"]}])
        with self.assertRaisesRegex(ValueError, "exactly one outcome"):
            check_cases([row], [row, row])
        with self.assertRaisesRegex(ValueError, "Frozen case evidence differs"):
            check_cases([row], [{**row, "menu": []}])


if __name__ == "__main__":
    unittest.main()
