"""Cover exact machine evidence and unsafe interpretation of optional fields."""

from pathlib import Path
from unittest import TestCase

from runtime.classifier import Classifier
from runtime.ingest import Product
from runtime.machine_function_search import MachineFunctionSearch, absent_function


class MachineFunctionScopeTest(TestCase):
    @classmethod
    def setUpClass(cls):
        bundle = Path(__file__).resolve().parents[1]
        engine = Classifier(bundle, method="lexical-v2")
        engine.warm()
        cls.search = MachineFunctionSearch(engine.catalog, engine.search)

    def supplied_machine(self, fields):
        evidence = ("ArticleName: Combihamer | Description: Boor- en beitelhamer | "
                    "Max. boordiameter in beton: 22 mm | " + fields)
        return Product("test-fixture.txt", "row:1", "TEST-TOOL", None, evidence, "nl")

    def test_declared_supply_selects_exact_battery_or_mains_leaf(self):
        for power, leaf in (("Nominale accuspanning: 18 V", "17148/17149/17168/17169"),
                            ("Voedingskabel: 4,0 m", "17148/17280/17293/17294")):
            with self.subTest(power=power):
                tool = self.supplied_machine("Trillingsniveau, beitelen: 9,2 m/s² | " + power)
                self.assertEqual(self.search.supported_leaf(tool), leaf)

    def test_zero_measured_chiseling_or_contradictory_mode_needs_review(self):
        for claims in ("Trillingsniveau, beitelen: 0,00 m/s²",
                       "Trillingsniveau, beitelen: 8 m/s² | Beitelfunctie: nee"):
            with self.subTest(claims=claims):
                self.assertIsNone(self.search.supported_leaf(self.supplied_machine("Voedingskabel: 4 m | " + claims)))
        self.assertFalse(absent_function("0 - 22 mm"))

    def test_conflicting_power_fields_do_not_support_either_leaf(self):
        tool = self.supplied_machine("Trillingsniveau, beitelen: 9,2 m/s² | "
                                    "Nominale accuspanning: 18 V | Voedingskabel: 4 m")
        self.assertIsNone(self.search.supported_leaf(tool))
