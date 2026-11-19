"""Verify variant identifiers, inherited evidence and legacy XML error handling."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from runtime.supplier_input import iter_file_products


FIXTURE = """<WebShopXML language="NL"><ProductGroup ID="g">
<Supplier ID="SUP"/><ProductName>Boormachine</ProductName>
<ProductGroupHeaders><Header ID="power" Description="Spanning"/></ProductGroupHeaders>
<ProductGroupClassification><Classification ID="IGNORE-LABEL"/></ProductGroupClassification>
<ProductGroupDetails><SubSpec>
<ProductDetail><ProductNumber>VAR-1</ProductNumber><ProductDescription>Snoerloos</ProductDescription>
<ProductDetailValues><Value ID="power" Unit="V">18</Value></ProductDetailValues>
<RelatedProducts><RelatedProduct><ProductNumber>IGNORE-PRODUCT</ProductNumber></RelatedProduct></RelatedProducts>
</ProductDetail><ProductDetail><OwnProductNumber>VAR-2</OwnProductNumber></ProductDetail>
</SubSpec></ProductGroupDetails></ProductGroup></WebShopXML>"""


class LegacySupplierTests(TestCase):
    def parse(self, source):
        with TemporaryDirectory() as scratch:
            path = Path(scratch) / "legacy.xml"
            path.write_text(source, encoding="utf-8")
            return list(iter_file_products(path, ".xml"))

    def test_normalizes_variants_without_embedded_labels(self):
        first, second = self.parse(FIXTURE)
        self.assertEqual((first.product_id, second.product_id), ("VAR-1", "VAR-2"))
        self.assertEqual((first.location, second.location), ("product:1", "product:2"))
        self.assertEqual(first.supplier_id, "SUP")
        self.assertEqual(first.language, "nl")
        self.assertIn("Boormachine", second.evidence)
        self.assertIn("Spanning: 18 V", first.evidence)
        self.assertNotIn("IGNORE", first.evidence)

    def test_reports_missing_identifier(self):
        first, failure = self.parse(FIXTURE.replace("<OwnProductNumber>VAR-2</OwnProductNumber>", ""))
        self.assertEqual(first.product_id, "VAR-1")
        self.assertEqual(failure.reason, "missing_product_id")

    def test_rejects_doctype(self):
        failure, = self.parse("<!DOCTYPE WebShopXML>" + FIXTURE)
        self.assertEqual(failure.reason, "malformed_or_unsafe_input")
