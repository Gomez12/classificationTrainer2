"""Check that dynamic product properties preserve the supplier-table contract."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from zipfile import ZIP_DEFLATED, ZipFile

from runtime.supplier_input import iter_file_products


def table(fields):
    reserved = ["ArticleGroupID", "SupplierArticleNumber", "ArticleID", "SupplierGLN", "ArticleName", "Description",
                "SpecificationHeader"]
    header = reserved + [f"{field}{number}" for number in range(1, len(fields) + 1) for field in ("Header", "Value")]
    cells = ["group-1", "", "", "", "Schroef met stalen draad", "Schroef voor staal", ""]
    cells.extend(item for pair in fields for item in pair)
    return "\t".join(header) + "\n" + "\t".join(cells) + "\n"


class TableProvenanceTests(TestCase):
    def test_dynamic_properties_cannot_replace_structural_metadata(self):
        content = table((("Article Id", "reference-only"), ("Vendor ID", "brand-only"), ("Taal", "Frans"),
                         ("SpecificationHeader", "other variant")))
        with TemporaryDirectory() as root:
            path = Path(root) / "items.zip"
            with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
                archive.writestr("table.txt", content)
            product, = iter_file_products(path, ".zip")
        self.assertIsNone(product.product_id)
        self.assertIsNone(product.supplier_id)
        self.assertEqual(product.reason, "missing_product_id")
        self.assertEqual(product.language, "nl")
        self.assertEqual(product.source, "items.zip!table.txt")
        self.assertEqual(product.location, "row:2")
        for name, value in (("Article Id", "reference-only"), ("Vendor ID", "brand-only"), ("Taal", "Frans"),
                            ("SpecificationHeader", "other variant")):
            self.assertIn(f"Product property {name}: {value}", product.evidence)

    def test_real_article_and_series_fields_keep_their_names(self):
        text = table((("Materiaal", "ijzer"),))
        header, values = text.splitlines()
        cells = values.split("\t")
        cells[1], cells[3], cells[6] = "ITEM-01", "SUP-01", "Serie met verschillende constructies"
        with TemporaryDirectory() as root:
            path = Path(root) / "items.txt"
            path.write_text(header + "\n" + "\t".join(cells) + "\n", encoding="utf-8")
            product, = iter_file_products(path, ".txt")
        self.assertEqual((product.product_id, product.supplier_id), ("ITEM-01", "SUP-01"))
        self.assertIn("SpecificationHeader: Serie met verschillende constructies", product.evidence)
        self.assertIn("Materiaal: ijzer", product.evidence)
