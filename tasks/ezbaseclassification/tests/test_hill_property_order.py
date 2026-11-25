"""Only promote a specific, unambiguous product option already on the shortlist."""

from types import SimpleNamespace
import unittest

from hill_property_order import ExplicitPropertyOrder


class ExplicitPropertyOrderTest(unittest.TestCase):
    def setUp(self):
        catalog = SimpleNamespace(
            leaves=("A", "B", "C", "D", "E"),
            nodes={
                "A": {"fr": "Adaptateur"},
                "B": {"fr": "Adaptateur de tuyau"},
                "C": {"fr": "Adaptateur, en laiton"},
                "D": {"fr": "Adaptateur électrique"},
                "E": {"fr": "Adaptateur électrique"},
            },
        )
        self.ranker = ExplicitPropertyOrder(catalog, {"name"})
        self.menu = ["A", "C", "D", "B"]

    def test_uses_explicit_localized_property_and_preserves_choices(self):
        evidence = "Name: Adaptateur | Caractéristique de la version commandée: de tuyau"
        self.assertEqual(self.ranker.prioritize(evidence, "fr-FR", self.menu), ["B", "A", "C", "D"])
        self.assertEqual(self.ranker.prioritize(evidence, "fr", self.menu[:-1]), self.menu[:-1])

    def test_preserves_menu_when_property_is_ambiguous_or_contextual(self):
        for evidence in (
            "Name: Adaptateur | Version: électrique",
            "Name: Adaptateur | Version: de tuyau | Matière: en laiton",
            "Name: Adaptateur | Description: Compatible avec un adaptateur de tuyau",
            "Name: Adaptateur | Name: Tuyau | Version: de tuyau",
        ):
            with self.subTest(evidence=evidence):
                self.assertEqual(self.ranker.prioritize(evidence, "fr", self.menu), self.menu)
