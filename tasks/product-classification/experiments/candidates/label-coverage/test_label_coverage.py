"""Check that explicit article evidence limits the catalog coverage signal."""

from pathlib import Path
from unittest import TestCase

from runtime.catalog import Catalog
from runtime.ingest import Product
from runtime.label_coverage_search import LabelCoverageSearch
from runtime.retrieval import ProductSearch


class LabelCoverageTests(TestCase):
    @classmethod
    def setUpClass(cls):
        path, = (Path(__file__).resolve().parents[1] / "resources").glob("ezbase-*.json.gz")
        catalog = Catalog(path)
        cls.search = LabelCoverageSearch(catalog, ProductSearch(catalog), "label_coverage_blend")

    def test_article_role_requires_a_match_in_article_text(self):
        self.assertEqual(self.search.support(("hinge", "steel"), {"cover"}, {"hinge", "steel"}, "en", "en"), 0)
        self.assertGreater(self.search.support(("hinge", "steel"), {"hinge"}, {"steel"}, "en", "en"),
                           self.search.support(("hinge", "steel"), {"hinge"}, set(), "en", "en"))

    def test_numbered_group_evidence_cannot_support_a_role_by_itself(self):
        value = "Name: Fasteners | Description: Continuous threaded mounting rod | Specification 1: Door hinges"
        product = Product("catalog.xml", "article:1", "DEMO", None, value, "en")
        _, support = self.search.views(product)
        for leaf in support:
            labels = self.search.labels[leaf]
            self.assertTrue(any(tokens and tokens[0] in {"fasteners", "continuous", "threaded", "mounting", "rod"}
                                for _, tokens in labels))
        ranking = self.search.retrieve_product(product, 8)
        self.assertEqual(len(ranking), len({leaf for leaf, _ in ranking}))
