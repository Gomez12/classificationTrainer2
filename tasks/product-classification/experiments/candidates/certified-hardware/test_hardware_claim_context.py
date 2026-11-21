"""Regression tests for options that apply to a different article property."""

from dataclasses import replace
from pathlib import Path
from unittest import TestCase

from runtime.catalog import Catalog
from runtime.hardware_claim_scope import ScopedCertifiedHardware
from runtime.ingest import Product


BUNDLE = Path(__file__).resolve().parents[1]


class HardwareClaimContextTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.guard = ScopedCertifiedHardware(Catalog(next((BUNDLE / "resources").glob("*.json.gz"))))

    def test_unrelated_build_option_preserves_an_explicit_certification(self):
        product = Product(
            "fixture.zip!articles.txt", "row:8", "CONTEXT-8", None,
            "ArticleName: Europrofielcilinder dubbel | Certificate value: door use | "
            "Lengte zijde A: 48 mm | Lengte zijde B: 63 mm | Keurmerk: SKG 2 | "
            "SpecificationHeader: Uitvoering met conventionele bediening. SKG 2. Optioneel modulair huis.", "nl-NL")
        self.assertEqual(self.guard.choose(product), "2508/2514/2540/2545")
        optional_grade = product.evidence.replace("SKG 2. Optioneel modulair huis.", "Optioneel leverbaar als SKG 2.")
        self.assertIsNone(self.guard.choose(replace(product, evidence=optional_grade)))
