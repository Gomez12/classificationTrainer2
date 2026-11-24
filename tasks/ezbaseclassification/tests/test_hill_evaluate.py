"""Regression tests for sampling families that span multiple sources."""

import unittest

from hill_evaluate import balanced_panel


class BalancedPanelTests(unittest.TestCase):
    def test_multiple_sources_do_not_repeat_a_family_before_variants(self):
        rows = [
            {"id": label, "source": source, "group": group, "fixture_language": "nl-NL",
             "format": "supplier-zip-tsv", "expected": f"{group}/1"}
            for label, source, group in (
                ("a1", "a", "1/2/3"),
                ("b1", "b", "1/2/3"),
                ("c1", "c", "1/2/3"),
                ("d1", "d", "1/2/4"),
            )
        ]
        panel = balanced_panel(rows, seed=7, target=len(rows))
        self.assertEqual({row["id"] for row in rows}, {row["id"] for row in panel})
        self.assertEqual(len(rows), len(panel))
        self.assertEqual(2, len({row["group"] for row in panel[:2]}))
