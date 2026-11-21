"""Check that offered hardware is resolved only for a coherent article claim."""

from dataclasses import replace
from pathlib import Path
from unittest import TestCase

from runtime.catalog import Catalog
from runtime.hardware_claim_scope import ScopedCertifiedHardware
from runtime.ingest import Product


BUNDLE = Path(__file__).resolve().parents[1]


class HardwareClaimScopeTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.guard = ScopedCertifiedHardware(Catalog(next((BUNDLE / "resources").glob("*.json.gz"))))

    def test_mechanical_profile_claim_belongs_to_one_variant(self):
        product = Product(
            "fixture.zip!articles.txt", "row:4", "SCOPE-4", None,
            "ArticleName: Europrofielcilinder dubbel | Lengte zijde A: 44 mm | Lengte zijde B: 53 mm | "
            "Keurmerk: SKG*** | SpecificationHeader: SKG*** voor dit artikel | Sleuteltype: keersleutel", "nl-NL")
        self.assertEqual(self.guard.choose(product), "2508/2514/2559/65265")
        for extra in (
            " | Description: Stiftsleutel of keersleutel naar keuze",
            " | Description: De meegeleverde sleutel is conventioneel.",
            " | SpecificationHeader: De omkeerbare sleutel is ook leverbaar.",
        ):
            with self.subTest(extra=extra):
                self.assertIsNone(self.guard.choose(replace(product, evidence=product.evidence + extra)))

    def test_family_only_rating_does_not_confirm_an_article(self):
        product = Product(
            "fixture.zip!articles.txt", "row:5", "SCOPE-5", None,
            "ArticleName: Europrofielcilinder dubbel | Lengte zijde A: 44 mm | Lengte zijde B: 53 mm | "
            "Keurmerk: SKG 3 voor de reeks | SpecificationHeader: SKG 3 voor dit artikel", "nl-NL")
        self.assertIsNone(self.guard.choose(product))

    def test_positive_hinge_evidence_cannot_override_another_bearing_field(self):
        product = Product(
            "fixture.zip!articles.txt", "row:6", "SCOPE-6", None,
            "ArticleName: Kogellagerscharnier | Lagering: kogellager | Type lagering: nylonring | "
            "Keurmerk: SKG 3 | SpecificationHeader: Rating SKG 3 voor dit artikel", "nl-NL")
        self.assertIsNone(self.guard.choose(product))
