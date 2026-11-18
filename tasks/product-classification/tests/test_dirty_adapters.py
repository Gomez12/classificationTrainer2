"""Regression cases for the experimental supplier-specific article readers."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

from defusedxml.common import DTDForbidden
from openpyxl import Workbook

TASK = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(TASK / "tools"), str(TASK / "deliverables/agenttrained")]
from dirty_adapters import records


class SupplierReadersTest(unittest.TestCase):
    def test_webshop_retains_variant_identity_and_context(self):
        document = """<Webshop xmlns="urn:example" language="nl-NL"><ArticleGroups>
        <ArticleGroup id="family"><Name>Protective glove</Name>
        <Supplier id="vendor"/><Classifications><Classification name="untrusted"/></Classifications>
        <SupplierHeaders><SupplierHeader id="size" name="Size"/></SupplierHeaders>
        <Articles><Article id="internal"><ArticleNumber>0009</ArticleNumber>
        <Description>Glove in &lt;b&gt;cowhide&lt;/b&gt;</Description>
        <SupplierProperties><Property header="size"><Value>10</Value></Property></SupplierProperties>
        </Article><Article id="fallback"><Description>Second glove</Description></Article></Articles>
        </ArticleGroup></ArticleGroups><RelatedArticles><Article id="unrelated"/></RelatedArticles></Webshop>"""
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "supplier.xml"
            path.write_text(document)
            positions = []
            results = list(records(path, positions.append))
        self.assertEqual([row.group for row in results], ["family", "family"])
        self.assertEqual([row.product.product_id for row in results], ["0009", "fallback"])
        self.assertEqual(results[0].product.supplier_id, "vendor")
        self.assertEqual(results[0].product.language, "nl-NL")
        self.assertIn("Protective glove", results[0].product.evidence)
        self.assertIn("Size: 10", results[0].product.evidence)
        self.assertIn("cowhide", results[0].product.evidence)
        self.assertNotIn("untrusted", results[0].product.evidence)
        self.assertEqual(positions[-1], len(document.encode()))

    def test_webshop_refuses_document_type_declarations(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "supplier.xml"
            path.write_text('<!DOCTYPE Webshop [<!ENTITY test "test">]><Webshop/>')
            with self.assertRaises(DTDForbidden):
                list(records(path, lambda position: None))

    def test_workbook_associates_attribute_columns_and_omits_source_labels(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "supplier.xlsx"
            workbook = Workbook()
            workbook.active.append(["ArticleGroupID", "SupplierArticleNumber", "ArticleID", "SupplierGLN",
                                    "Description", "ClassificationLevel4", "Header1", "Value1", "Unit1"])
            workbook.active.append(["family", "0019", "internal", "vendor", "Protective gloves",
                                    "Made-up class", "Length", 24, "cm"])
            workbook.save(path)
            articles = list(records(path, lambda position: None))
        self.assertEqual(len(articles), 1)
        self.assertEqual(articles[0].product.product_id, "0019")
        self.assertEqual(articles[0].group, "family")
        self.assertIn("Length: 24 cm", articles[0].product.evidence)
        self.assertNotIn("Made-up class", articles[0].product.evidence)


if __name__ == "__main__":
    unittest.main()
