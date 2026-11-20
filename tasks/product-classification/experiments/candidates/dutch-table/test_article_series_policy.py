"""Exercise the packaged source-context scope through the classifier."""

from pathlib import Path
from unittest import TestCase
from unittest.mock import MagicMock, patch

from runtime.article_series_policy import ArticleSeriesSearch
from runtime.classifier import Classifier
from runtime.ingest import Product


BUNDLE = Path(__file__).resolve().parents[1]


class ArticleSeriesTests(TestCase):
    def test_routes_only_named_articles_with_series_text(self):
        lexical = MagicMock()
        with patch("runtime.article_series_policy.ArticleFieldSearch") as factory:
            focused = factory.return_value
            search = ArticleSeriesSearch(lexical)
            search.retrieve("Description: Steunklem", 8, "nl")
            lexical.retrieve.assert_called_once_with("Description: Steunklem", 8, "nl")
            evidence = "Description: Steunklem | SpecificationHeader: The wider range includes clamps"
            search.retrieve(evidence, 8, "nl")
            focused.retrieve.assert_called_once_with(evidence, 8, "nl")

    def test_returns_structured_review_for_explicitly_unknown_scoped_article(self):
        runner = Classifier(BUNDLE)
        item = Product("fixture.zip!articles.txt", "row:2", "ITEM", "SUPPLIER",
                       "Description: Product blijft onbekend | SpecificationHeader: Beschrijving van de serie.",
                       "nl")
        result, diagnostics = runner.classify(item)
        classification, = result["Classification"]
        self.assertEqual(classification["Status"], "needs_review")
        self.assertEqual(classification["Reason"]["Code"], "insufficient_information")
        self.assertEqual(result["Source"]["Locator"], item.location)
        self.assertEqual(result["ProductId"], item.product_id)
        self.assertIsNone(diagnostics["model_seconds"])
