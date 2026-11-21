"""Check the sealed hinge-only rating scope against nearby mechanical roles."""

from pathlib import Path
from unittest import TestCase

from runtime.classifier import Classifier
from runtime.ingest import Product


class HardwareBearingScopeTest(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runtime = Classifier(Path(__file__).resolve().parents[1])

    def test_recovery_only_admits_the_corresponding_ball_bearing_leaf(self):
        product = Product("example.zip!articles.txt", "row:1", "HINGE", None,
                          "ArticleName: Kogellagerscharnier | Description: Stalen scharnier SKG2 | "
                          "Lagering: Stalen kogellagers | Keurmerk: SKG 2", "nl-NL")
        self.assertEqual(self.runtime.certified_hardware.choose(product), "2508/2861/3115/3116")

    def test_competing_bearing_stays_outside_the_recovery(self):
        product = Product("example.zip!articles.txt", "row:2", "NYLON", None,
                          "ArticleName: Kogellagerscharnier | Description: Scharnier SKG2 | "
                          "Lagering: Nylon of kogellager | Keurmerk: SKG2", "nl-NL")
        self.assertIsNone(self.runtime.certified_hardware.choose(product))

    def test_cylinder_never_activates_the_sealed_hinge_recovery(self):
        product = Product("example.zip!articles.txt", "row:3", "CYLINDER", None,
                          "ArticleName: Profielcilinder dubbel SKG2 | Description: Vaste stiftkernen | "
                          "Certificaat: SKG2 | Soort profielcilinder: Dubbele profielcilinder", "nl-NL")
        self.assertIsNone(self.runtime.certified_hardware.choose(product))
