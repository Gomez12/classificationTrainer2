"""Validate the two sealed correction rules against the released catalog."""

import json
from pathlib import Path
from unittest import TestCase

from runtime.catalog import Catalog
from runtime.declared_interface_guard import DeclaredInterfaceGuard


BUNDLE = Path(__file__).resolve().parents[1]
TUBE_OPTIONS = ["10838/14758/14781/14792", "10838/12152/12205/12207", "10838/12152/12205/65882"]
REDUCER_OPTIONS = ["18438/19278/75443/75473", "18438/18945/19072/19073", "18438/18945/19072/19075"]
TUBE = ("ArticleName: Pijpsleutel | Description: Pijpsleutel met 15x18 mm opening | "
        "Sleutelwijdte: 15x18 mm | SpecificationHeader: Dubbelzijdig staalbuis voor buitenmontage")
REDUCER = ("ArticleName: Verloopnippel | Description: Verloopnippel met verschillende buitendraadmaten | "
           "Materiaal: Messing | Draadsoort1: BSPT | Draadsoort2: BSPT | "
           "Binnendraad/Buitendraad1: Buitendraad | Binnendraad/Buitendraad2: Buitendraad")


class DeclaredInterfaceTests(TestCase):
    @classmethod
    def setUpClass(cls):
        manifest = json.loads((BUNDLE / "manifest.json").read_text())
        cls.guard = DeclaredInterfaceGuard(Catalog(BUNDLE / manifest["catalog"]["path"]))

    def correction(self, text, options):
        return self.guard.compare(text, options[0], options)[2]

    def test_confirmed_metric_requires_an_offered_leaf(self):
        self.assertEqual(self.correction(TUBE, TUBE_OPTIONS), TUBE_OPTIONS[1])
        self.assertIsNone(self.correction(TUBE, TUBE_OPTIONS[:1]))

    def test_insulated_and_spark_free_tools_stay_in_their_original_scope(self):
        for qualification in ("VDE isolatie", "vonkvrij"):
            self.assertIsNone(self.correction(TUBE + " " + qualification, TUBE_OPTIONS))

    def test_dimensions_of_a_different_role_do_not_resolve_a_tool(self):
        key = TUBE.replace("Dubbelzijdig staalbuis voor buitenmontage", "Stalen buis voor een deurslot")
        self.assertIsNone(self.correction(key, TUBE_OPTIONS))

    def test_mates_with_tapered_threads_and_base_material(self):
        self.assertEqual(self.correction(REDUCER, REDUCER_OPTIONS), REDUCER_OPTIONS[1])
        stainless = REDUCER.replace("Materiaal: Messing", "Materiaal: RVS")
        self.assertEqual(self.correction(stainless, REDUCER_OPTIONS), REDUCER_OPTIONS[2])

    def test_uncertain_supply_and_supported_eurocone_are_preserved(self):
        for text in (REDUCER + " | Description: Bestelregel nog onbekend.",
                     REDUCER.replace("Draadsoort2: BSPT", "Draadsoort2: BSPP"),
                     REDUCER.replace("Materiaal: Messing", "Materiaal: messing of rvs")):
            self.assertIsNone(self.correction(text, REDUCER_OPTIONS))
