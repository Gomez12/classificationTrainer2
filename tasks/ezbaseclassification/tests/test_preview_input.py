"""Verify file-reader selection and compatibility with the existing preview input paths."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

from openpyxl import Workbook

from teacher import RELEASE

sys.path.insert(0, str(RELEASE))

from runtime.supplier_input import iter_file_products as original_reader
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.change_workbook import CHANGE_COLUMNS
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.preview_input import iter_file_products


class PreviewInputTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name)

    def test_ordinary_csv_retains_its_description_and_type(self):
        path = self.folder / "articles.csv"
        path.write_text("ProductId,Description,Type\nA-2,Aluminum shaft,Replacement part\n")
        self.assertEqual(list(iter_file_products(path, ".csv")), list(original_reader(path, ".csv")))

    def test_single_column_csv_retains_id_only_records(self):
        path = self.folder / "articles.csv"
        path.write_text("ProductId\nA-2\n")
        self.assertEqual(list(iter_file_products(path, ".csv")), list(original_reader(path, ".csv")))

    def test_supplier_csv_accepts_its_encoding_and_explicit_format(self):
        path = self.folder / "article-data.bin"
        path.write_bytes("Artikelnummer;Kurztext;Langtext\nD-23;Türscharnier;für Stahltür\n".encode("cp1252"))
        product, = iter_file_products(path, ".csv")
        self.assertEqual(product.product_id, "D-23")
        self.assertIn("Name: Türscharnier", product.evidence)

    def test_supplier_and_standard_workbook_sheets_keep_their_evidence(self):
        path = self.folder / "articles.xlsx"
        workbook = Workbook()
        workbook.active.append(["Artikelnummer", "Kurztext"])
        workbook.active.append(["D-23", "Türscharnier"])
        standard = workbook.create_sheet("Inventory")
        standard.append(["SKU", "Description", "Type"])
        standard.append(["A-2", "Aluminum shaft", "Replacement part"])
        workbook.create_sheet("Instructions").append(["Use the inventory and supplier tabs"])
        workbook.save(path)
        workbook.close()
        products = list(iter_file_products(path, ".xlsx"))
        self.assertEqual([row.product_id for row in products], ["D-23", "A-2"])
        self.assertIn("Name: Türscharnier", products[0].evidence)
        self.assertIn("Description: Aluminum shaft", products[1].evidence)

    def test_bmecat_xml_preserves_identity_description_and_language(self):
        path = self.folder / "supplier.xml"
        path.write_text("""<BMECAT version="2005">
          <HEADER><CATALOG><LANGUAGE>ger</LANGUAGE></CATALOG></HEADER>
          <T_NEW_CATALOG><PRODUCT><SUPPLIER_PID>D-23</SUPPLIER_PID>
          <PRODUCT_DETAILS><DESCRIPTION_SHORT>Türscharnier</DESCRIPTION_SHORT></PRODUCT_DETAILS>
          </PRODUCT></T_NEW_CATALOG>
        </BMECAT>""")
        product, = iter_file_products(path, ".xml")
        self.assertEqual((product.product_id, product.language, product.reason), ("D-23", "de", None))
        self.assertIn("Name: Türscharnier", product.evidence)

    def test_compact_code_review_requires_change_columns_and_no_description(self):
        path = self.folder / "changes.xlsx"
        workbook = Workbook()
        changes = workbook.active
        headers = sorted(CHANGE_COLUMNS)
        changes.append([*headers, "Kurztext"])
        for sku, model, description in [("A-1", "XT6-800", None), ("A-2", "XT6-800", "Schalter"),
                                        ("A-3", "AS-i T-connector", None)]:
            fields = {"bestellnummer": sku, "marke": "ABB", "typ": model}
            changes.append([*(fields.get(key) for key in headers), description])
        other = workbook.create_sheet("Supplier")
        other.append(["Bestellnummer", "Marke", "Typ"])
        other.append(["A-4", "ABB", "XT6-800"])
        workbook.save(path)
        workbook.close()

        compact, described, descriptive_model, other_layout = iter_file_products(path, ".xlsx")
        self.assertEqual((compact.product_id, compact.evidence, compact.reason), ("A-1", "", None))
        self.assertIn("Name: Schalter", described.evidence)
        self.assertIn("Model: AS-i T-connector", descriptive_model.evidence)
        self.assertIn("Model: XT6-800", other_layout.evidence)

    def test_datanorm_retains_the_article_identity(self):
        path = self.folder / "catalog.001"
        path.write_bytes("V;Version 5\nA;N;D-23;;Türscharnier;Stahltür\n".encode("cp850"))
        product, = iter_file_products(path, ".001")
        self.assertEqual(product.product_id, "D-23")
        self.assertIn("Name: Türscharnier", product.evidence)


if __name__ == "__main__":
    unittest.main()
