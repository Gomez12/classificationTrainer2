"""Regression tests for deterministic ingestion and GS1 evidence constraints."""

from io import BufferedReader, BytesIO
from pathlib import Path
import sys
import unittest

TASK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK / "assets/python/source-readers"))
sys.path.insert(0, str(TASK / "deliverables/agenttrained/runtime"))

from defusedxml.common import DTDForbidden
from supplier_sources import delimited_records, table_records, xml_rows
from trade_fields import basic_fields, check_mass_pair, measurement_options, valid_gtin


class InputTests(unittest.TestCase):
    def test_table_keeps_source_fields_and_leading_zeroes(self):
        source = [["SupplierArticleNumber", "ArticleGroupID", "Description", "Brand", "SupplierArticleGTIN"],
                  ["00042", "g1", "Drill driver", "Maker", "00012345600012"],
                  ["", "g2", "Missing identifier", "", ""]]
        product, problem = table_records(source, "export.tsv", "en")
        self.assertEqual(product["product_id"], "00042")
        self.assertEqual(product["gtin"], "00012345600012")
        self.assertEqual(product["ordinal"], 2)
        self.assertEqual(product["explicit_fields"]["3541"][0]["source_field"], "Brand")
        self.assertEqual(product["explicit_fields"]["3517"][0]["language_code"], "en")
        self.assertIsNone(problem["product_id"])

    def test_delimited_long_field_and_multiline_quotes(self):
        value = "a" * 160_000
        source = f'SupplierArticleNumber\tDescription\n42\t"{value}\nsecond line"\n43\tfollowing\n'
        records = list(delimited_records(BufferedReader(BytesIO(source.encode())), "example.tsv"))
        self.assertEqual([r["product_id"] for r in records], ["42", "43"])

    def test_webshop_tsv_does_not_swallow_rows_after_literal_quote(self):
        header = ("ArticleGroupID\tSupplierGLN\tSupplierName\tSupplierArticleNumber\t"
                  "SupplierArticleGTIN\tOwnArticleNumber\tDescription\tBrand\n")
        source = (header + '1\t999\tSupplier\t001\t\t\t" inch fixing\tBrand\n'
                  + '2\t999\tSupplier\t002\t\t\t"multi-line\nvalue"\tBrand\n'
                  + "3\t999\tSupplier\t003\t\t\tClean description\tBrand\n")
        records = list(delimited_records(BufferedReader(BytesIO(source.encode())), "archive.txt"))
        self.assertEqual([r["product_id"] for r in records], ["001", "002", "003"])
        self.assertEqual([r["ordinal"] for r in records], [2, 3, 5])
        self.assertTrue(records[0]["explicit_fields"]["3517"][0]["value"].startswith('"'))
        self.assertIn("multi-line", records[1]["explicit_fields"]["3517"][0]["value"])

    def test_xml_disallows_document_type(self):
        source = b'<!DOCTYPE Webshop [<!ENTITY payload "content">]><Webshop language="9"/>'
        with self.assertRaises(DTDForbidden):
            list(xml_rows(BufferedReader(BytesIO(source)), "example.xml", {}))

    def test_webshop_transfers_article_and_group_provenance(self):
        content = b"""<Webshop version="3.1" language="12">
          <ArticleGroup id="00"><Name>Foret</Name><Brand>Maker</Brand>
            <Supplier name="Provider"/><Articles><Article id="x">
              <ArticleNumber>0005</ArticleNumber><ArticleGtin>00012345600012</ArticleGtin>
              <Description>Foret pour acier</Description>
            </Article></Articles>
          </ArticleGroup></Webshop>"""
        record, = xml_rows(BufferedReader(BytesIO(content)), "archive.zip!supplier.xml", {})
        self.assertEqual(record["product_id"], "0005")
        self.assertEqual(record["source"], "archive.zip!supplier.xml")
        self.assertEqual(record["explicit_fields"]["3517"][0]["language_code"], "fr")


class FieldTests(unittest.TestCase):
    def test_gtin_digit_checks(self):
        self.assertTrue(valid_gtin("00012345600012"))
        self.assertTrue(valid_gtin("96385074"))
        self.assertFalse(valid_gtin("00012345600013"))
        values, issues = basic_fields({"gtin": "00012345600013"})
        self.assertEqual(values, [])
        self.assertEqual(issues[0]["kind"], "invalid_value")

    def test_measurement_spans_preserve_context_and_decimal(self):
        fields = measurement_options("2,5 l net. Verpakt 3 kg. Ongespecificeerd: 1.000 g.")
        self.assertEqual(set(fields), {"2.5 LTR", "3 KGM"})
        self.assertEqual(fields["2.5 LTR"]["value"], 2.5)
        self.assertIn("2,5 l", fields["2.5 LTR"]["evidence_excerpt"])

    def test_gross_weight_comparison_requires_known_packaging_and_market(self):
        net = {"value": 1.2, "unit_code": "KGM"}
        gross = {"value": 1100, "unit_code": "GRM"}
        self.assertEqual(check_mass_pair(net, gross, "528", True)["status"], "failed")
        self.assertIsNone(check_mass_pair(net, gross, "276", True))
        self.assertIsNone(check_mass_pair(net, gross, "528", False))
        self.assertIsNone(check_mass_pair(net, gross, None, True))


if __name__ == "__main__":
    unittest.main()
