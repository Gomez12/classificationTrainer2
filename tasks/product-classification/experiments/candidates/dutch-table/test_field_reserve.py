"""Verify the protected field shortlist against the official packaged catalog."""

from pathlib import Path
from unittest import TestCase

from runtime.article_series_policy import ArticleSeriesSearch
from runtime.catalog import Catalog
from runtime.field_reserve_retrieval import FieldReserveSearch
from runtime.retrieval import ProductSearch


class FieldReserveTests(TestCase):
    @classmethod
    def setUpClass(cls):
        path, = (Path(__file__).resolve().parents[1] / "resources").glob("ezbase-*.json.gz")
        cls.catalog = Catalog(path)
        search = ProductSearch(cls.catalog)
        cls.reference = ArticleSeriesSearch(search)
        cls.candidate = FieldReserveSearch(search, "field_rank_reserve")

    def test_keeps_leading_candidates_and_issues_distinct_catalog_leaves(self):
        evidence = ("ArticleName: Koppeling voor rubber slang | Description: Geleverd als messing eindkap "
                    "| Materiaal: messing | SpecificationHeader: Overzicht van PVC en rubber slangen")
        original = self.reference.retrieve(evidence, 8, "nl")
        updated = self.candidate.retrieve(evidence, 8, "nl")
        self.assertEqual(updated[:4], original[:4])
        self.assertEqual(len(updated), 8)
        leaves = {leaf for leaf, _ in updated}
        self.assertEqual(len(leaves), len(updated))
        self.assertTrue(all(leaf in self.catalog.nodes and leaf.count("/") == 3 for leaf in leaves))

    def test_unstructured_input_uses_original_ranking(self):
        evidence = "single galvanized steel screw and hex nut"
        self.assertEqual(self.candidate.retrieve(evidence, 8, "en"), self.reference.retrieve(evidence, 8, "en"))
