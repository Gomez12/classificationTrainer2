"""Verify language output without changing the original product record."""

from dataclasses import replace
from pathlib import Path
import unittest

from runtime.classifier import Classifier
from runtime.ingest import Product


class CatalogLanguageMetadataTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runtime = Classifier(Path(__file__).resolve().parents[1], method="lexical-v2")
        cls.sample = Product("fixture.json", "$", "fixture", None,
                             "Name: Dubbele steeksleutel | Description: Steeksleutel met twee open bekken", "und")

    def test_language_fallback_only_enriches_output(self):
        result = self.runtime.finish(self.sample, "needs_review", "ambiguous_product")
        self.assertEqual(result["InputLanguage"], "nl")
        self.assertEqual(self.sample.language, "und")
        self.assertEqual(result["Classification"][0]["Status"], "needs_review")

    def test_language_hint_preserves_explicit_tag_and_invalid_input(self):
        for product, tag in ((replace(self.sample, language="fr"), "fr"),
                             (replace(self.sample, reason="missing_product_id", product_id=None), "und")):
            result = self.runtime.finish(product, "invalid_input" if product.reason else "needs_review",
                                         product.reason or "ambiguous_product")
            self.assertEqual(result["InputLanguage"], tag)
