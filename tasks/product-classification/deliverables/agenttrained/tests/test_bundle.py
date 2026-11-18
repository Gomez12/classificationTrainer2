"""Portable regression tests for file ingestion and the runtime contract."""

from io import BytesIO
import json
from pathlib import Path
import unittest
from zipfile import ZipFile

from jsonschema import ValidationError
from openpyxl import Workbook

from runtime.classifier import Classifier
from runtime.ingest import safe_parse


BUNDLE = Path(__file__).resolve().parents[1]


class BundleTests(unittest.TestCase):
    def setUp(self):
        self.classifier = Classifier(BUNDLE, method="lexical")

    def assert_records(self, raw, suffix, ids):
        products = list(safe_parse(raw, "input" + suffix, suffix))
        self.assertEqual([item.product_id for item in products], ids)
        self.assertEqual(len({(product.source, product.location) for product in products}), len(ids))
        return products

    def test_unstructured_and_tabular_inputs(self):
        self.assert_records(b"Article number: X1\nSteel hammer\nSKU: X2\nScrew", ".txt", ["X1", "X2"])
        self.assert_records(b"SKU;Description\n001;Pliers\n002;Ratchet", ".csv", ["001", "002"])
        self.assert_records(b"SKU\tDescription\n001\tPliers", ".tsv", ["001"])
        self.assert_records(b'{"sku":"001"}\n{bad\n{"sku":"002"}', ".jsonl", ["001", None, "002"])
        self.assert_records(b'<Articles><Article ID="ABC"><Name>Pliers</Name></Article><Article ID="DEF" /></Articles>',
                            ".xml", ["ABC", "DEF"])
        workbook = Workbook()
        workbook.active.append(["Artikelnummer", "Omschrijving"])
        workbook.active.append(["00091", "Rolmaat"])
        workbook.create_sheet("Second").append(["EAN", "Name"])
        workbook["Second"].append(["00029", "Rivet"])
        data = BytesIO()
        workbook.save(data)
        self.assert_records(data.getvalue(), ".xlsx", ["00091", "00029"])

    def test_nested_json_preserves_supplier_and_unclassified_products(self):
        result = self.assert_records((BUNDLE / "examples/synthetic-products.json").read_bytes(),
                                     ".json", ["DEMO-001", "DEMO-002", "DEMO-003", None])
        self.assertEqual([item.supplier_id for item in result], ["DEMO"] * 4)
        unknown, _ = self.classifier.classify(result[2])
        invalid, _ = self.classifier.classify(result[3])
        self.assertEqual(unknown["Classification"][0]["Reason"]["Code"], "insufficient_information")
        self.assertEqual(invalid["Classification"][0]["Status"], "invalid_input")

    def test_archives_keep_member_trace_and_reject_traversal(self):
        data = BytesIO()
        with ZipFile(data, "w") as archive:
            archive.writestr("catalog/products.csv", "sku,description\n01,Spanner")
            archive.writestr("bad.txt", "No product identity")
        products = self.assert_records(data.getvalue(), ".zip", ["01", None])
        self.assertTrue(products[0].source.endswith("!catalog/products.csv"))
        data = BytesIO()
        with ZipFile(data, "w") as archive:
            archive.writestr("../outside.json", "{}")
        product = next(safe_parse(data.getvalue(), "unsafe.zip", ".zip"))
        self.assertEqual(product.reason, "malformed_or_unsafe_input")

    def test_schema_language_and_catalog_validation(self):
        catalog = self.classifier.catalog
        leaf = catalog.leaves[0]
        self.assertEqual(len(catalog.leaves), 25_934)
        self.assertEqual(catalog.language("en-GB", leaf), "en")
        self.assertEqual(catalog.language("es-ES", leaf), "nl-NL")
        product = next(safe_parse(b'{"ProductId":"0005","Description":"Catalog fixture"}', "file.json", ".json"))
        detail = catalog.result(leaf, "nl-NL")
        result = self.classifier.finish(product, "classified", detail=detail)
        result["Classification"][0]["EzBaseClassification"] = None
        with self.assertRaises(ValidationError):
            self.classifier.validator.validate(result)
        with self.assertRaises(ValueError):
            catalog.result("1/2/3/0", "nl-NL")

    def test_model_failure_is_a_structured_error(self):
        runtime = Classifier(BUNDLE)
        product = next(safe_parse(b'{"sku":"23","title":"Forstner bit for woodworking"}', "file.json", ".json"))
        output, _ = runtime.classify(product)
        self.assertEqual(output["ProductId"], "23")
        self.assertEqual(output["Classification"][0]["Status"], "error")
        json.dumps(output, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
