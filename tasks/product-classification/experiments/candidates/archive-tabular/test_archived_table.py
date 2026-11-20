"""Test the archived supplier table's typed evidence and archive boundaries."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZipFile

from runtime.supplier_input import iter_file_products
from runtime.tabular_supplier import archived_tabular_records


HEADER = "ArticleGroupID\tSupplierArticleNumber\tArticleID\tArticleName\tHeader1\tValue1\tClassificationLevel4\n"


class ArchivedTableTests(TestCase):
    def archive(self, entries):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "supplier.zip"
        with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
            for name, content in entries.items():
                archive.writestr(name, content)
        return path

    def test_streams_groups_rows_and_ids_without_source_labels(self):
        path = self.archive({"products.txt": HEADER + 'g\t001\ti1\t"Pompslang"\tMateriaal\trubber\tAMBIENT\n'
                                                      'g\t\ti2\tKoppeling\t\t\tAMBIENT\n',
                             "__MACOSX/._products.txt": "metadata"})
        records = list(archived_tabular_records(path))
        self.assertEqual([item.group for item in records], ["g", "g"])
        first, second = iter_file_products(path, ".zip")
        self.assertEqual((first.product_id, second.product_id), ("001", "i2"))
        self.assertEqual((first.location, second.location), ("row:2", "row:3"))
        self.assertEqual(first.source, "supplier.zip!products.txt")
        self.assertIn("Materiaal: rubber", first.evidence)
        self.assertNotIn("AMBIENT", first.evidence)

    def test_preserves_an_invalid_row_and_continues(self):
        path = self.archive({"products.tsv": HEADER + "broken\trow\n\ng\t002\ti2\tBorstel\t\t\t\n"})
        first, second = iter_file_products(path, ".zip")
        self.assertEqual(first.reason, "malformed_record")
        self.assertEqual((second.product_id, second.location), ("002", "row:4"))

    def test_retains_other_zip_text_support(self):
        path = self.archive({"product.txt": "ProductId: ITEM\nDescription: Werkbank\n"})
        product, = iter_file_products(path, ".zip")
        self.assertEqual(product.product_id, "ITEM")

    def test_rejects_unsafe_archive_members(self):
        path = self.archive({"../products.txt": HEADER + "g\t001\ti1\tBorstel\t\t\t\n"})
        product, = iter_file_products(path, ".zip")
        self.assertEqual(product.reason, "malformed_or_unsafe_input")

    def test_enforces_payload_limit(self):
        path = self.archive({"products.txt": HEADER + "g\t001\ti1\tBorstel\t\t\t\n"})
        with patch("runtime.supplier_archive.MAX_XML_BYTES", 32):
            product, = iter_file_products(path, ".zip")
        self.assertEqual(product.reason, "malformed_or_unsafe_input")
