"""Keep supplier dialect recognition narrow and check identity and row failures."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from runtime.supplier_input import iter_file_products


HEADER = "ArticleGroupID\tSupplierArticleNumber\tArticleID\tArticleName\tHeader3\tValue3\tClassificationLevel4\n"


class TabularSupplierTests(TestCase):
    def parse(self, payload, suffix=".txt"):
        with TemporaryDirectory() as scratch:
            path = Path(scratch) / ("supplier" + suffix)
            path.write_text(payload, encoding="utf-8-sig")
            return list(iter_file_products(path, suffix))

    def test_reads_literal_quotes_and_dynamic_fields(self):
        first, second = self.parse(
            HEADER + 'family\t001\ti1\t"Pompslang" 25 m\tKleur\tzilver\tIGNORE\n'
            'family\t\ti2\tSlangkoppeling\t\t\tIGNORE\n'
        )
        self.assertEqual((first.product_id, second.product_id), ("001", "i2"))
        self.assertEqual((first.location, second.location), ("row:2", "row:3"))
        self.assertIn('"Pompslang" 25 m', first.evidence)
        self.assertIn("Kleur: zilver", first.evidence)
        self.assertNotIn("IGNORE", first.evidence)

    def test_malformed_record_does_not_hide_following_row(self):
        invalid, valid = self.parse(HEADER + "family\t003\nfamily\t004\ti4\tSlang\t\t\t\n", ".tsv")
        self.assertEqual(invalid.reason, "malformed_record")
        self.assertEqual(valid.product_id, "004")
        self.assertEqual(valid.location, "row:3")

    def test_leaves_plain_text_evidence_available(self):
        record, = self.parse("ProductId: ITEM\nDescription: Werkbank\n")
        self.assertEqual(record.product_id, "ITEM")
