"""Verify product identity and conflict checks on representative input records."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from framework.methodology.state import write_json
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.catalog_order_conflict import incompatible_ordered_variants
from teacher import RELEASE, verified_additional_profiles

sys.path.insert(0, str(RELEASE))
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.downloaded_supplier import records_for, table_records


class DownloadedInputsTest(unittest.TestCase):
    def test_profiled_downloads_can_be_reused_with_exact_input_fingerprints(self):
        downloaded = "DirtyInputData/Download/catalog.xml"
        current = {"DirtyInputData/original.zip": "original", downloaded: "download"}
        profiles = {downloaded: {"sha256": "download"}}
        state = {"sessions": [{"evaluation": "experiments/previous.json"}]}
        with TemporaryDirectory() as temporary, patch("teacher.TASK", Path(temporary)):
            write_json(Path(temporary) / state["sessions"][0]["evaluation"], {
                "additional_input_profiles": {**profiles, "DirtyInputData/removed.csv": {"sha256": "removed"}}
            })
            self.assertEqual(verified_additional_profiles(current, ["original.zip"], state, None), profiles)
            self.assertEqual(verified_additional_profiles(current, ["original.zip"], state, profiles), profiles)
            with self.assertRaisesRegex(ValueError, "current verified profile"):
                verified_additional_profiles({**current, downloaded: "new"}, ["original.zip"], state, None)
            with self.assertRaisesRegex(ValueError, "current verified profile"):
                verified_additional_profiles(current, ["original.zip"], state, {})
            with self.assertRaisesRegex(ValueError, "original DirtyInput"):
                verified_additional_profiles(current, ["missing.zip"], state, None)

    def test_namespaced_bmecat_has_primary_identity_and_localized_description(self):
        with TemporaryDirectory() as temporary:
            file = Path(temporary) / "supplier.xml"
            file.write_text('''<?xml version="1.0"?>
                <BMECAT xmlns="http://www.bmecat.org/bmecat/2005" version="2005">
                  <HEADER><CATALOG><LANGUAGE>ger</LANGUAGE><LANGUAGE>eng</LANGUAGE></CATALOG>
                  <SUPPLIER><SUPPLIER_NAME>Example</SUPPLIER_NAME></SUPPLIER></HEADER>
                  <T_NEW_CATALOG><PRODUCT><SUPPLIER_PID>00001</SUPPLIER_PID><PRODUCT_DETAILS>
                    <DESCRIPTION_SHORT lang="de">Kabelverschraubung</DESCRIPTION_SHORT>
                    <DESCRIPTION_SHORT lang="en">Cable gland</DESCRIPTION_SHORT>
                  </PRODUCT_DETAILS><PRODUCT_FEATURES><REFERENCE_FEATURE_SYSTEM_NAME>ETIM</REFERENCE_FEATURE_SYSTEM_NAME>
                    <REFERENCE_FEATURE_GROUP_ID>EXCLUDED-CLASS</REFERENCE_FEATURE_GROUP_ID>
                  </PRODUCT_FEATURES></PRODUCT></T_NEW_CATALOG>
                </BMECAT>''', encoding="utf-8")
            profile = {}
            product, = records_for(file, profile)
        self.assertEqual((product.product_id, product.supplier_id, product.language), ("00001", "Example", "de"))
        self.assertEqual(product.evidence, "Name: Kabelverschraubung")
        self.assertEqual(profile["localized_evidence"], {"de", "en"})

    def test_price_only_csv_keeps_identity_without_inventing_description(self):
        with TemporaryDirectory() as temporary:
            file = Path(temporary) / "price.csv"
            file.write_text("Artikelnummer;Preis\n000012;12,40\n", encoding="utf-8")
            product, = records_for(file, {})
        self.assertEqual(product.product_id, "000012")
        self.assertEqual(product.evidence, "")

    def test_observed_workbook_name_columns_preserve_product_identity(self):
        for header in ("Productnaam", "Pro Name"):
            with self.subTest(header=header):
                rows = iter((("Artikelnummer", header, "Product classificatie"), ("00012", "Cable gland", "1.1.1.7")))
                product, = table_records(rows, Path("supplier.xlsx"), "Articles", {})
                self.assertEqual((product.product_id, product.evidence), ("00012", "Name: Cable gland"))

    def test_datanorm_supplement_is_separate_from_article_record(self):
        with TemporaryDirectory() as temporary:
            file = Path(temporary) / "products.001"
            file.write_bytes(b"V example\r\nA;N;0007;00;Montageschiene;Aus Stahl\r\nB;N;0007;Meta\r\n")
            product, = records_for(file, {})
        self.assertEqual(product.product_id, "0007")
        self.assertEqual(product.language, "de")
        self.assertEqual(product.evidence, "Name: Montageschiene | Description: Aus Stahl")

    def test_two_translated_order_fields_for_one_leaf_do_not_conflict(self):
        agreement = SimpleNamespace(descriptions={"description"}, order_fields={"ordered variant", "bestelde uitvoering"},
                                    items={"steel": {"1/2/3/4"}, "staal": {"1/2/3/4"}, "nylon": {"1/2/3/5"}})
        self.assertFalse(incompatible_ordered_variants("Ordered variant: steel | Bestelde uitvoering: staal", agreement))
        self.assertTrue(incompatible_ordered_variants("Ordered variant: steel | Description: Ordered variant: nylon", agreement))
        self.assertFalse(incompatible_ordered_variants("Ordered variant: steel | Description: Nylon cover included", agreement))


if __name__ == "__main__":
    unittest.main()
