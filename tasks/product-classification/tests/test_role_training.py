"""Regression coverage for distinct product roles sharing one candidate list."""

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

TASK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK / "tools"))
from role_training import role_loss, role_schedule


class RoleTrainingTest(unittest.TestCase):
    def setUp(self):
        self.paths = ["1/2/3/4", "1/2/5/6", "1/2/7/8"]
        self.catalog = SimpleNamespace(nodes=dict.fromkeys(self.paths))
        self.rows = [
            {"id": "title", "group": "pair", "evidence_case": "title_role", "expected": self.paths[0],
             "role_contrast": {"options": self.paths, "in_base": True}},
            {"id": "description", "group": "pair", "evidence_case": "description_role",
             "expected": self.paths[1], "role_contrast": {"options": self.paths, "in_base": False}},
            {"id": "insufficient", "group": "pair", "evidence_case": "unresolved_role", "expected": None,
             "role_contrast": {"options": self.paths, "in_base": False}},
        ]

    def test_preserves_base_and_keeps_both_roles_with_their_review_control(self):
        ordinary = {"id": "ordinary"}
        base, groups = role_schedule([ordinary, *self.rows], self.catalog, 3, 37)
        self.assertEqual([row["id"] for row in base], ["ordinary", "title"])
        self.assertEqual([row["id"] for row in groups[0]], ["description", "title", "insufficient"])

    def test_rejects_inconsistent_option_sets(self):
        self.rows[-1]["role_contrast"]["options"] = self.paths[::-1]
        with self.assertRaisesRegex(ValueError, "common option list"):
            role_schedule(self.rows, self.catalog, 3, 37)

    def test_shared_roles_backpropagate_to_opposite_options_and_review(self):
        try:
            import torch
        except ImportError:
            self.skipTest("The optional training dependency is unavailable")
        products = {row["id"]: SimpleNamespace(evidence=row["id"]) for row in self.rows}
        model = SimpleNamespace(tokens={letter: index for index, letter in enumerate("ABCX")})
        engine = SimpleNamespace(catalog=self.catalog, instructions="", model=model)
        logits, rankings = {}, {}

        def format_record(instructions, evidence, catalog, paths):
            rankings[evidence] = paths.copy()
            return evidence

        def choose(evidence, tokens):
            self.assertEqual(tokens, [0, 1, 2, 3])
            logits[evidence] = torch.zeros((1, 4), requires_grad=True)
            return logits[evidence]

        _, groups = role_schedule(self.rows, self.catalog, 3, 37)
        loss, margins = role_loss(torch, groups[0], products, engine, format_record, choose, "ABCX",
                                  {"weight": 0.5, "gap": 1.25}, 9)
        loss.backward()
        self.assertEqual(margins, [0.0, 0.0])
        self.assertEqual(len({tuple(paths) for paths in rankings.values()}), 1)
        for row in self.rows:
            options = rankings[row["id"]]
            index = options.index(row["expected"]) if row["expected"] else len(options)
            self.assertLess(logits[row["id"]].grad[0, index].item(), 0)


if __name__ == "__main__":
    unittest.main()
