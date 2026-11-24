"""Verify that explicit negative scope does not erase supplied-item descriptions."""

import unittest

from hill_reference_roles import evidence_without_reference


class ReferenceRolesTest(unittest.TestCase):
    def test_explicit_reference_is_removed_only_with_clear_supply(self):
        article = "Description: Ter referentie, niet meegeleverd: scharnier. | Geleverd artikel: Pomp"
        self.assertEqual(evidence_without_reference(article), "Geleverd artikel: Pomp")
        missing_supply = article.replace("Geleverd artikel", "Name")
        self.assertEqual(evidence_without_reference(missing_supply), missing_supply)
        conflicting = article + " | Delivered item: Motor"
        self.assertEqual(evidence_without_reference(conflicting), conflicting)

    def test_later_description_sentences_stay_visible(self):
        article = "Description: Not supplied: hinge. The pump is made of brass. | Delivered item: Pump"
        self.assertEqual(
            evidence_without_reference(article),
            "Description: The pump is made of brass. | Delivered item: Pump",
        )

    def test_positive_descriptions_and_ambiguous_compatibility_stay_visible(self):
        article = "Description: Hinge suitable for wooden doors. | Delivered item: Hinge"
        self.assertEqual(evidence_without_reference(article), article)
