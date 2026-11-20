"""Verify that score spacing changes independently of the fused candidate order."""

from pathlib import Path
from unittest import TestCase

from runtime.catalog import Catalog
from runtime.field_rank_fusion import FieldRankFusion
from runtime.field_score_spacing import FieldScoreSpacing
from runtime.ingest import Product
from runtime.retrieval import ProductSearch
from runtime.xml_context_search import XMLContextSearch


class FieldScoreSpacingTests(TestCase):
    def test_fusion_keeps_order_and_uses_baseline_scores(self):
        source, = (Path(__file__).resolve().parents[1] / "resources").glob("ezbase-*.json.gz")
        lexical = ProductSearch(Catalog(source))
        baseline = XMLContextSearch(lexical, "xml_rank_article_fields")
        fusion = FieldRankFusion(lexical, "field_rank_fusion")
        original_scores = FieldScoreSpacing(lexical)
        article = Product("table.tsv", "row:1", "DEMO", None,
                          "Name: Pipe wrench | Description: Adjustable wrench for tubing | Material: Steel", "en")
        spaced = original_scores.retrieve_product(article, 8)
        self.assertEqual(len(spaced), 8)
        self.assertEqual([leaf for leaf, _ in spaced],
                         [leaf for leaf, _ in fusion.retrieve_product(article, 8)])
        self.assertEqual([score for _, score in spaced],
                         [score for _, score in baseline.retrieve_product(article, 8)])
