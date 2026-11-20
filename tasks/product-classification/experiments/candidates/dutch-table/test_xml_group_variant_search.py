"""Verify that numbered group context can support a single catalog variant."""

from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from runtime.catalog import Catalog
from runtime.ingest import Product
from runtime.retrieval import ProductSearch
from runtime.xml_group_variant_search import XMLGroupVariantSearch, administrative_article


class XMLGroupVariantSearchTests(TestCase):
    @classmethod
    def setUpClass(cls):
        source, = (Path(__file__).resolve().parents[1] / "resources").glob("ezbase-*.json.gz")
        cls.catalog = Catalog(source)
        cls.search = XMLGroupVariantSearch(cls.catalog, ProductSearch(cls.catalog))

    def test_administrative_text_excludes_identifiable_articles(self):
        self.assertTrue(administrative_article("Stock entry in bay B, boxed", "en"))
        self.assertTrue(administrative_article("Référence en stock au rayon B, en boîte", "fr"))
        self.assertFalse(administrative_article("Stock entry: replacement handle", "en"))
        self.assertFalse(administrative_article("Stock entry in bay B, boxed", "und"))

    def product(self, group, extra=""):
        evidence = ("Description: Voorraadregel, nieuw in vak en in doos | Name: Raamboom niet afsluitbaar"
                    f" | Specification 1: {group}{extra}")
        return Product("demo.xml", "article:1", "TEST", None, evidence, "nl-NL")

    def test_group_can_restore_one_variant_to_the_leading_rank(self):
        product = self.product("Elke voorraadregel wordt in rvs geleverd.")
        ranked = self.search.retrieve_product(product, 8)
        leading = self.catalog.nodes[ranked[0][0]]["nl-NL"]
        self.assertEqual(leading, "Raamboom niet afsluitbaar, rvs")

    def test_multiple_group_variants_preserve_article_first_retrieval(self):
        product = self.product("Deze serie heeft een rvs variant en een gelakt variant.")
        with patch.object(self.search.focused, "retrieve", return_value=[]) as focused:
            self.search.retrieve_product(product, 8)
        focused.assert_called_once()

    def test_typed_article_information_preserves_article_first_retrieval(self):
        product = self.product("De uitvoering is rvs.", " | Materiaal: staal")
        with patch.object(self.search.baseline, "retrieve") as base:
            self.search.retrieve_product(product, 8)
        base.assert_not_called()
