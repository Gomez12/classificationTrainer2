"""Regression checks for confirming the sold role and the actual power source."""

from unittest import TestCase

from runtime.legacy_article_options import focused_article_evidence


def evidence(name, details):
    return f"Name: {name} | Brand: Fixture | Specification: {details} | Description: {name} | Type: TEST-0042"


class ConfirmedLegacyTests(TestCase):
    def test_battery_driver_uses_own_article_evidence(self):
        source = evidence("Boor-/schroefmachine op accu", "De boor-/schroefmachine heeft een verwisselbare accu.")
        focused = focused_article_evidence(source, "confirmed_article")
        self.assertIn("Boor-/schroefmachine op accu", focused)
        self.assertNotIn("TEST-0042", focused)

    def test_mains_driver_preserves_original_evidence(self):
        source = evidence("230 V boor-/schroefmachine", "Met netstekker. De machine heeft geen accu.")
        self.assertIsNone(focused_article_evidence(source, "confirmed_article"))

    def test_holster_preserves_original_evidence(self):
        source = evidence("Boor-/schroefmachine holster", "Het holster houdt het accugereedschap aan de riem.")
        self.assertIsNone(focused_article_evidence(source, "confirmed_article"))

    def test_extra_official_field_disables_shortening(self):
        source = evidence("Schroefbit PH2", "Het schroefbit PH2 heeft een vaste punt.") + " | Profiel: PH2"
        self.assertIsNone(focused_article_evidence(source, "confirmed_article"))
