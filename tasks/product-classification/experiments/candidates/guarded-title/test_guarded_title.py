"""Check corroborated titles and safe fallback in the standalone package."""

from pathlib import Path
import unittest

from runtime.classifier import Classifier
from runtime.ingest import normalized


class GuardedTitleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = Classifier(Path(__file__).resolve().parents[1])

    def product(self, name, description):
        return normalized({
            "ProductId": "title-fixture", "ArticleName": name, "Description": description, "Language": "nl",
        }, "fixture.json", "$[0]")

    def test_complete_article_and_localized_output(self):
        product = self.product("Whiteboard", "Whiteboard, magnetisch oppervlak en aluminium lijst")
        result, details = self.engine.classify(product, "de")
        entry = result["Classification"][0]
        self.assertEqual((result["ProductId"], result["Source"]["Locator"]), ("title-fixture", "$[0]"))
        self.assertEqual(entry["EzBaseClassification"]["Classification4Id"], "45771")
        self.assertEqual(entry["EzBaseClassification"]["DescriptionLanguage"], "de")
        self.assertIsNone(entry["Confidence"])
        self.assertIsNone(details["model_seconds"])

    def test_falls_back_for_variant_and_compatibility(self):
        for title, description in (
            ("Sneeuwschuiver", "Sneeuwschuiver, rvs, staal-steel"),
            ("Aftapkraan", "Aftapkraan, 3/4 inch, voor stapelcontainer"),
            ("Acculader", "Acculader, 18 V, uitgang voor verwisselbare accu"),
            ("Jerrycan", "Jerrycan, PE, 20 liter met schroefdop"),
        ):
            with self.subTest(title=title):
                self.assertIsNone(self.engine.direct_title.choose(self.product(title, description)))
