"""Verify lossless sequencing of sold evidence when a device reference is present."""

import unittest

from hill_prioritize_sold_fields import prioritize


class SoldFieldOrderTests(unittest.TestCase):
    def ordered(self, evidence):
        return prioritize(evidence, {"name"}, str.casefold)

    def test_places_explicit_delivered_item_before_device_context(self):
        evidence = "Description: Fits equipment model NX-200. | Name: Fuse | Delivered item: Fuse, ceramic | Material: ceramic"
        expected = "Name: Fuse | Delivered item: Fuse, ceramic | Material: ceramic | Description: Fits equipment model NX-200."
        self.assertEqual(self.ordered(evidence), expected)
        self.assertEqual(self.ordered(expected), expected)

    def test_preserves_contradictory_or_incomplete_identity(self):
        for evidence in (
            "Name: Fuse | Fits on model: NX-200 | Delivered item: Fuse | Delivered item: Holder",
            "Name: Fuse | Name: Holder | Fits on model: NX-200 | Material: ceramic",
            "Name: Fuse | Fits on model: NX-200",
        ):
            with self.subTest(evidence=evidence):
                self.assertEqual(self.ordered(evidence), evidence)
