"""Keep the original article ranking when the group evidence agrees with its leader."""

from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from runtime.catalog import Catalog
from runtime.ingest import Product
from runtime.retrieval import ProductSearch
from runtime.xml_group_variant_search import XMLGroupVariantSearch


class XMLGroupVariantLeadTests(TestCase):
    def test_group_scope_keeps_an_already_supported_leading_leaf(self):
        source, = (Path(__file__).resolve().parents[1] / "resources").glob("ezbase-*.json.gz")
        catalog = Catalog(source)
        paths = {catalog.nodes[path]["nl-NL"]: path for path in catalog.leaves}
        supported = paths["Raamboom niet afsluitbaar, rvs"]
        other = paths["Raamboom niet afsluitbaar, gelakt"]
        engine = XMLGroupVariantSearch(catalog, ProductSearch(catalog))
        evidence = ("Description: Voorraadregel, nieuw in vak en in doos | Name: Raamboom niet afsluitbaar"
                    " | Specification 1: Elke voorraadregel wordt in rvs geleverd.")
        article = Product("demo.xml", "article:1", "TEST", None, evidence, "nl-NL")
        article_ranked = [(supported, 9.25), (other, 7.75)]
        group_ranked = [(supported, 17.25), (other, 6.0)]
        with (patch.object(engine.baseline, "retrieve", return_value=group_ranked),
              patch.object(engine.focused, "retrieve", return_value=article_ranked)):
            self.assertEqual(engine.retrieve_product(article, 8), article_ranked)
