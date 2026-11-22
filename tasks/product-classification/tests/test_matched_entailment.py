"""Verify the experimental support training keeps paired article labels aligned."""

from pathlib import Path
from random import Random
import sys
import unittest


TASK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK / "tools"))
from matched_entailment import contrast_loss, schedule


def row(identity, group, supported, expected="catalog-leaf"):
    return {"evidence_key": identity, "model_evidence": identity, "group": group,
            "expected": expected, "supported": supported}


class MatchedEntailmentTest(unittest.TestCase):
    def test_pairs_and_review_use_distinct_products_first(self):
        records = [row(identity, group, supported)
                   for identity, group in (("one", "first"), ("variation", "first"), ("two", "second"))
                   for supported in (False, True)]
        records.append(row("missing", "control", False, None))
        nth = schedule(records, Random(17), 3)
        self.assertEqual({nth(1)[0]["group"], nth(2)[0]["group"]}, {"first", "second"})
        self.assertEqual([entry["supported"] for entry in nth(1)], [True, False])
        self.assertEqual(nth(1)[0]["evidence_key"], nth(1)[1]["evidence_key"])
        self.assertEqual([entry["expected"] for entry in nth(3)], [None])

    def test_malformed_pair_is_rejected(self):
        positive = row("one", "first", True)
        negative = {**row("one", "first", False), "model_evidence": "replaced"}
        with self.assertRaisesRegex(ValueError, "changed its normalized product"):
            schedule([positive, negative], Random(17), 3)

    def test_gradient_supports_exact_candidate_and_rejects_alternative(self):
        try:
            import torch
        except ImportError:
            self.skipTest("The optional training dependency is unavailable")

        unit = (row("one", "first", True), row("one", "first", False))
        logits = {status: torch.zeros((1, 2), requires_grad=True) for status in (True, False)}
        loss, separation = contrast_loss(torch, unit, lambda row: logits[row["supported"]], 1.5, 0.3)
        loss.backward()
        self.assertEqual(separation, 0)
        self.assertLess(logits[True].grad[0, 0].item(), 0)
        self.assertLess(logits[False].grad[0, 1].item(), 0)


if __name__ == "__main__":
    unittest.main()
