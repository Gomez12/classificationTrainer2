"""Regression tests for certified hardware and the standalone review path."""

from dataclasses import replace
from pathlib import Path
from unittest import TestCase

from runtime.classifier import Classifier
from runtime.hardware_claim_scope import ScopedCertifiedHardware
from runtime.ingest import Product
from runtime.semantic import ABSTAIN, CHOICES


BUNDLE = Path(__file__).resolve().parents[1]
ORDINARY = "2508/2514/2540/2545"
REVERSIBLE = "2508/2514/2540/2555"
KNOB = "2508/2514/2540/2544"
UNRATED_HINGE = "2508/2861/3093/3094"
RATED_HINGE = "2508/2861/3115/3116"


def article(name="Europrofielcilinder dubbel", fields=""):
    return Product(
        "fixture.zip!fixture.txt", "row:3", "FIXTURE-3", None,
        f"ArticleName: {name} | Length: 65 mm | Keurmerk: SKG** | "
        f"Lengte zijde A: 35 mm | Lengte zijde B: 30 mm | "
        f"SpecificationHeader: Stalen profielcilinder. keurmerk: SKG**{fields}", "nl-NL")


class Score:
    def __init__(self, choice):
        self.choice = choice

    def choose(self, conversation, choices):
        return {letter: (-1 if letter == self.choice else -10)
                for letter in (*CHOICES[:choices], ABSTAIN)}, 0.01


class FixedSearch:
    def __init__(self, engine, paths):
        self.baseline = type("Baseline", (), {"lexical": engine.search})()
        self.ranked = [(path, 5.0) for path in paths]

    def retrieve_product(self, product, limit):
        return self.ranked[:limit]

    def query(self, product):
        return None


class CertifiedHardwareTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = Classifier(BUNDLE)
        cls.engine.search = object()
        cls.guard = ScopedCertifiedHardware(cls.engine.catalog)

    def test_ordinary_knob_and_reversible_resolve_to_distinct_exact_leaves(self):
        self.assertEqual(self.guard.choose(article()), ORDINARY)
        self.assertEqual(self.guard.choose(article("Europrofielcilinder dubbel met knop")), KNOB)
        self.assertEqual(self.guard.choose(article(fields=" | Sleuteltype: keersleutel")), REVERSIBLE)

    def test_conflicting_optional_and_compatibility_evidence_remain_reviewable(self):
        for product in (
            article(fields=" | Sleuteltype: optioneel met keersleutel"),
            article(fields=" | Sleuteltype: keersleutel conventioneel"),
            article(fields=" | SKG: SKG 3"),
            article(fields=" | Soort profielcilinder: halve profielcilinder"),
            article("Europrofielcilinder dubbel montagebout"),
            replace(article(), source="fixture.xml"),
            replace(article(), evidence=article().evidence.replace("keurmerk: SKG**", "keurmerk onbekend")),
        ):
            with self.subTest(product=product):
                self.assertIsNone(self.guard.choose(product))

    def test_only_recovers_a_semantically_reviewed_offered_path(self):
        product = Product("fixture.zip!fixture.txt", "row:4", "FIXTURE-4", None,
                          "ArticleName: Kogellagerscharnier | Description: Stalen buitenscharnier SKG 2 | "
                          "Lagering: gesloten kogellager | Keurmerk: SKG2", "nl-NL")
        self.engine.series_search = FixedSearch(self.engine, [UNRATED_HINGE, RATED_HINGE])
        self.engine.model = Score(ABSTAIN)
        result, diagnostics = self.engine.classify(product)
        output, = result["Classification"]
        self.assertEqual(output["Status"], "classified")
        self.assertEqual(diagnostics["certified_hardware"], RATED_HINGE)
        self.assertEqual(diagnostics["candidates"], [UNRATED_HINGE, RATED_HINGE])
        self.assertIsNone(output["Confidence"])

        self.engine.model = Score(CHOICES[0])
        result, diagnostics = self.engine.classify(product)
        self.assertEqual(result["Classification"][0]["EzBaseClassification"]["Classification4Id"], "3094")
        self.assertNotIn("certified_hardware", diagnostics)

        self.engine.series_search = FixedSearch(self.engine, [UNRATED_HINGE, ORDINARY])
        self.engine.model = Score(ABSTAIN)
        result, diagnostics = self.engine.classify(product)
        self.assertEqual(result["Classification"][0]["Reason"], {"Code": "no_supported_candidate"})
        self.assertNotIn("certified_hardware", diagnostics)
