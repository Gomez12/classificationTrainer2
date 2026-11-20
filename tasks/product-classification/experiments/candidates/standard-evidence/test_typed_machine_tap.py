"""Test the standalone tap route across active catalog distinctions."""

from pathlib import Path
import unittest

from runtime.classifier import Classifier
from runtime.ingest import normalized


class TypedMachineTapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = Classifier(Path(__file__).resolve().parents[1])

    def article(self, name, **fields):
        return normalized({"ProductId": "TAP-FIXTURE", "Name": name, **fields}, "synthetic.json", "fixture:1")

    def test_coordinated_hole_types_receive_a_valid_localized_leaf(self):
        article = self.article("NPT machine tap", **{"Hole type": "for blind and through holes", "Thread type": "NPT"})
        result, details = self.engine.classify(article, requested="en")
        self.assertEqual(result["ReleaseVersion"], self.engine.manifest["release_id"])
        self.assertEqual(result["Classification"][0]["Status"], "classified")
        expected = self.engine.catalog.result("14938/15275/15336/15350", "en")
        self.assertEqual(result["Classification"][0]["EzBaseClassification"], expected)
        self.assertIsNone(details["model_seconds"])

    def test_specific_g_and_french_hole_types(self):
        fixtures = (
            ("Taraud machine G 1/8", {"Type de filetage": "BSP", "Exécution": "borgne"},
             "14938/15275/15336/334074"),
            ("Machinetap DIN 371 métrique", {"Convient pour trous aveugles": "Non",
             "Convient pour trous traversants": "Oui", "Type de filetage": "Métrique"},
             "14938/15275/15336/15372"),
        )
        for name, attributes, expected in fixtures:
            with self.subTest(name=name):
                self.assertEqual(self.engine.typed_machine_tap.choose(self.article(name, **attributes)), expected)

    def test_related_roles_and_ambiguous_variants_use_fallback(self):
        examples = (
            self.article("HSS machine tap kit UNC", **{"Hole type": "for blind holes", "Thread type": "UNC"}),
            self.article("Combi-Tap machine tap", **{"Hole type": "for through holes", "Thread type": "Metric"}),
            self.article("Taraud machine NPT", **{"Type de trou": "Trous aveugles et traversants",
                         "Specification 1": "Disponible en No1 outil seul et No2 jeu de tarauds"}),
            self.article("Machine tap UNC for blind holes", **{"Hole type": "for through holes"}),
        )
        for article in examples:
            with self.subTest(article=article.evidence):
                self.assertIsNone(self.engine.typed_machine_tap.choose(article))


if __name__ == "__main__":
    unittest.main()
