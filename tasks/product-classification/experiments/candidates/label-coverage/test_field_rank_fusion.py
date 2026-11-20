"""Check deterministic ranking and evidence selection in the sealed package."""

from pathlib import Path
from unittest import TestCase

from runtime.catalog import Catalog
from runtime.field_rank_fusion import FieldRankFusion
from runtime.ingest import Product
from runtime.retrieval import ProductSearch


class FieldRankFusionTests(TestCase):
    def test_limits_preserve_the_order_of_the_same_product(self):
        source, = (Path(__file__).resolve().parents[1] / "resources").glob("ezbase-*.json.gz")
        catalog = Catalog(source)
        search = FieldRankFusion(ProductSearch(catalog), "field_rank_fusion")
        article = Product("table.tsv", "row:1", "DEMO", None,
                          "Name: Pipe wrench | Description: Adjustable wrench for tubing | Material: Steel", "en")
        candidates = search.retrieve_product(article, 24)
        self.assertEqual(search.retrieve_product(article, 8), candidates[:8])
        self.assertEqual(len(candidates), len({leaf for leaf, _ in candidates}))
        self.assertTrue(all(leaf in catalog.leaves for leaf, _ in candidates))
