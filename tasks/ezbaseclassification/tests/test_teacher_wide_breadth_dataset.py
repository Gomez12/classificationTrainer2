"""Protect existing review supervision when rebuilding training menus."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

from teacher_wide_breadth_dataset import WIDTH, make_menu


class TrainingMenuTests(unittest.TestCase):
    def test_wide_replay_preserves_review_labels(self):
        options = [f"1/2/3/{index}" for index in range(WIDTH + 1)]
        expected = options[-1]
        catalog = SimpleNamespace(nodes={path: {"en": path} for path in options})
        row = {"id": "replayed-article", "source_leaf": expected, "language": "en",
               "evidence": "Article type unspecified", "target": 0}
        with patch("teacher_wide_breadth_dataset.menu_rank", return_value=options[:-1]):
            review = make_menu(None, catalog, row, set(options), options, 0, 43)
            exact = make_menu(None, catalog, {**row, "target": 1}, set(options), options, 0, 43)
        self.assertEqual(review["target"], 0)
        self.assertNotIn(expected, review["paths"])
        self.assertEqual(exact["paths"][exact["target"] - 1], expected)
