"""Check streaming, traceability, fallback, and archive constraints."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from zipfile import ZIP_DEFLATED, ZipFile

from runtime.supplier_input import iter_file_products


XML = """<Webshop language="12"><ArticleGroups><ArticleGroup id="g">
<Name>Produit de test</Name><Articles><Article id="i"><ArticleNumber>TEST-1</ArticleNumber>
<Description>Raccord en acier</Description></Article></Articles>
</ArticleGroup></ArticleGroups></Webshop>"""


class SupplierArchiveTests(TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "suppliers.zip"

    def parse(self, members):
        with ZipFile(self.path, "w", compression=ZIP_DEFLATED) as archive:
            for name, content in members.items():
                archive.writestr(name, content)
        return list(iter_file_products(self.path, ".zip"))

    def test_streams_and_preserves_member_locator(self):
        product, = self.parse({"payload.xml": XML, "__MACOSX/._payload.xml": b"metadata"})
        self.assertEqual((product.product_id, product.language), ("TEST-1", "fr"))
        self.assertEqual((product.source, product.location), ("suppliers.zip!payload.xml", "article:1"))
        self.assertIn("Raccord en acier", product.evidence)

    def test_keeps_generic_zip_support(self):
        product, = self.parse({"article.json": '{"sku":"GEN-1","Name":"Lamp"}'})
        self.assertEqual(product.product_id, "GEN-1")

    def test_rejects_traversal_even_with_a_valid_payload(self):
        product, = self.parse({"payload.xml": XML, "../unsafe.xml": XML})
        self.assertEqual(product.reason, "malformed_or_unsafe_input")

    def test_rejects_an_excessively_expanding_xml(self):
        product, = self.parse({"payload.xml": XML + " " * 100000})
        self.assertEqual(product.reason, "malformed_or_unsafe_input")

    def test_rejects_xml_doctype(self):
        product, = self.parse({"payload.xml": "<!DOCTYPE Webshop>" + XML})
        self.assertEqual(product.reason, "malformed_or_unsafe_input")
