"""Verify catalog cutter decisions through the independent runtime."""

from pathlib import Path
import unittest

from runtime.classifier import Classifier
from runtime.ingest import normalized


class StructuredCuttingToolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = Classifier(Path(__file__).resolve().parents[1])

    def article(self, name, **fields):
        return normalized({"ProductId": "CUTTER-FIXTURE", "Name": name, **fields},
                          "synthetic.json", "fixture:1")

    def test_material_distinguishes_drills_with_the_same_din(self):
        products = (
            (self.article("Solid carbide twist drill DIN 338", DIN="338"), "14938/14939/15022/81138"),
            (self.article("Foret hélicoïdal HSS DIN338", VACARME="338"), "14938/14939/15022/15038"),
        )
        for product, path in products:
            with self.subTest(product=product.evidence):
                result, diagnostic = self.engine.classify(product, requested="fr")
                self.assertEqual(result["Classification"][0]["EzBaseClassification"],
                                 self.engine.catalog.result(path, "fr"))
                self.assertEqual(result["ReleaseVersion"], self.engine.manifest["release_id"])
                self.assertIsNone(diagnostic["model_seconds"])

    def test_included_angle_and_coolant_role_have_independent_proof(self):
        cases = (
            (self.article("HSS countersink 90° DIN 335", **{"Included angle": "90 degrees",
                "Specification 1": "Cutting edge has a 45 degree phase."}), "14938/14939/15057/15065"),
            (self.article("Verzinkboor 14 x 60 mm", Specification="HSS-staal. Inclusieve verzinkhoek van 90 graden."),
             "14938/14939/15057/15065"),
            (self.article("Solid carbide twist drill with coolant holes", **{"Coolant feed": "Yes"}),
             "14938/14939/15022/15029"),
        )
        for product, path in cases:
            with self.subTest(product=product.evidence):
                self.assertEqual(self.engine.structured_cutting_tool.choose(product), path)

    def test_competing_standards_sets_and_unconfirmed_angles_use_fallback(self):
        cases = (
            self.article("VHM twist drill DIN1897RN", Description="VHM spiraalboor DIN6539", DIN="6539"),
            self.article("Set of HSS countersinks DIN 335 90°", **{"Included angle": "90 degrees"}),
            self.article("HSS countersink 90° DIN 335", **{"Included angle": "100 degrees"}),
            self.article("Solid carbide twist drill with internal coolant", **{"Coolant feed": "No"}),
        )
        for product in cases:
            with self.subTest(product=product.evidence):
                self.assertIsNone(self.engine.structured_cutting_tool.choose(product))


if __name__ == "__main__":
    unittest.main()
