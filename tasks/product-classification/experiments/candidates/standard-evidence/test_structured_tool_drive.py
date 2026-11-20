"""Verify scoped drive decisions in the deployable catalog runtime."""

from pathlib import Path
import unittest

from runtime.classifier import Classifier
from runtime.ingest import normalized


class StructuredToolDriveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = Classifier(Path(__file__).resolve().parents[1])

    def article(self, name, **typed):
        return normalized({"ProductId": "DRIVE-FIXTURE", "Name": name, **typed}, "synthetic.json", "fixture:1")

    def test_mounting_drive_and_imperial_working_size_are_independent(self):
        article = self.article('Socket spanner 1/2" twelve-sided', **{
            "Tool connection size": "4-sided (1/2'')", "Key width": "15/16 inch",
            "Specification 1": "Drive: twelve-sided Material: chrome vanadium steel",
        })
        result, diagnostics = self.engine.classify(article, requested="en")
        target = self.engine.catalog.result("10838/11204/11208/11217", "en")
        self.assertEqual(result["Classification"][0]["EzBaseClassification"], target)
        self.assertEqual(result["ReleaseVersion"], self.engine.manifest["release_id"])
        self.assertIsNone(diagnostics["model_seconds"])

    def test_certified_driver_and_spark_plug_socket_routes(self):
        fixtures = (
            ("Douille tournevis Torx isolante", {"Profil 1": "Torx", "Carré d’entraînement": '3/8"',
                "Norme": "IEC 60900"}, "10838/11204/11208/249527"),
            ("Spark plug socket", {"Square drive": '3/8"', "Drive profile": "hexagon",
                "Wrench size": "18 mm"}, "10838/11204/11208/11210"),
        )
        for name, typed, expected in fixtures:
            with self.subTest(name=name):
                product = self.article(name, **typed)
                self.assertEqual(self.engine.structured_tool_drive.choose(product), expected)

    def test_roles_with_unavailable_or_conflicting_evidence_use_fallback(self):
        fixtures = (
            self.article("Douille E-Torx isolante", **{"Profil 1": "E-Torx", "Carré d’entraînement": '3/8"',
                         "Norme": "IEC 60900"}),
            self.article("Embout Torx percé", **{"Torx": "T20", "Avec perçage": "Non"}),
            self.article("Non-sparking hexagon socket", **{"Square drive": '1/2"', "Drive profile": "hexagon",
                         "Wrench size": "20 mm", "Material": "Chrome-vanadium steel"}),
        )
        for product in fixtures:
            with self.subTest(product=product.evidence):
                self.assertIsNone(self.engine.structured_tool_drive.choose(product))


if __name__ == "__main__":
    unittest.main()
