"""Exercise the standalone machine evidence route and its fallbacks."""

from pathlib import Path
import unittest

from runtime.classifier import Classifier
from runtime.ingest import normalized


class MachineEvidenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = Classifier(Path(__file__).resolve().parents[1])

    def product(self, title, description, **attributes):
        return normalized({
            "ProductId": "machine-fixture", "Name": title, "Description": description, **attributes,
        }, "fixture.json", "$[0]")

    def test_power_selects_hierarchy_and_retains_identity(self):
        product = self.product("230 V Heggenschaar", "Heggenschaar met netsnoer")
        result, details = self.engine.classify(product, "de")
        entry = result["Classification"][0]
        self.assertEqual((result["ProductId"], result["Source"]["Locator"]), ("machine-fixture", "$[0]"))
        self.assertEqual(entry["Status"], "classified")
        self.assertEqual(entry["EzBaseClassification"]["Classification2Id"], "17280")
        self.assertEqual(entry["EzBaseClassification"]["Classification4Id"], "17568")
        self.assertEqual(entry["EzBaseClassification"]["DescriptionLanguage"], "de")
        self.assertIsNone(entry["Confidence"])
        self.assertIsNone(details["model_seconds"])

    def test_mount_or_special_form_continues_to_existing_pipeline(self):
        for title, description in (
            ("Koffer voor cirkelzaag", "Compatibele reiskoffer zonder cirkelzaag"),
            ("Akku Tisch-Kreissäge 18 V", "Kreissäge als stationäres Tischgerät mit Akku"),
            ("Acculader inclusief accu", "Acculader met accu, samen verkrijgbaar"),
            ("230 V Heggenschaar", "Hedge trimmer replacement part only"),
        ):
            with self.subTest(title=title):
                product = self.product(title, description)
                self.assertIsNone(self.engine.machine_evidence.choose(product))

    def test_battery_and_combustion_are_different_paths(self):
        battery = self.product("36 V Grasmaaier", "Grasmaaier met Li-ion accu")
        combustion = self.product("4-takt Gazonmaaier", "Gazonmaaier met benzinemotor")
        for product, path in (
            (battery, "17148/17149/17251/17258"),
            (combustion, "17148/17695/17703/17706"),
        ):
            self.assertEqual(self.engine.machine_evidence.choose(product), path)
