"""Exercise the packaged typed fastener route with independent synthetic inputs."""

from pathlib import Path
import unittest

from runtime.classifier import Classifier
from runtime.ingest import normalized


class StructuredStandardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = Classifier(Path(__file__).resolve().parents[1])

    def article(self, name, **fields):
        return normalized({"ProductId": "NORM-FIXTURE", "Name": name, "Language": "fr", **fields},
                          "synthetic.json", "fixture:1")

    def test_title_corroborates_the_galvanized_din_variant(self):
        article = self.article("Boulon à tête hexagonale DIN 931", DIN="931", ISO="4014",
                               Matériau="acier", Finition="galvanisé")
        result, diagnostics = self.engine.classify(article, requested="fr")
        decision = result["Classification"][0]
        self.assertEqual(result["ReleaseVersion"], self.engine.manifest["release_id"])
        self.assertEqual(decision["Status"], "classified")
        self.assertEqual(decision["EzBaseClassification"], self.engine.catalog.result("1/417/467/491", "fr"))
        self.assertIsNone(decision["Confidence"])
        self.assertIsNone(diagnostics["model_seconds"])

    def test_french_drive_and_electrogalvanized_finish(self):
        cases = (
            ("Vis à métaux DIN 84 tête cylindrique", {"DIN": "84", "Matériel": "acier",
                "Édition": "galvanisé électrolytiquement", "Couleur": "bleu", "Conduire": "fente"}, "1/23/87/147"),
            ("Vis autoperceuse DIN 7504N", {"DIN": "7504N", "Matériau": "acier",
                "Finition": "zingué", "Dispositif de serrage": "PH-3"}, "1/23/189/46327"),
        )
        for title, fields, expected in cases:
            with self.subTest(title=title):
                article = self.article(title, **fields)
                self.assertEqual(self.engine.structured_standard.choose(article), expected)

    def test_conflicting_shape_or_unconfirmed_norm_use_fallback(self):
        cases = (
            self.article("Vis cylindrique à six pans DIN 912", DIN="912", Matériau="acier",
                         Finition="tête fraisée"),
            self.article("Vis cylindrique acier", DIN="912", Matériau="acier"),
        )
        for article in cases:
            with self.subTest(article=article):
                self.assertIsNone(self.engine.structured_standard.choose(article))


if __name__ == "__main__":
    unittest.main()
