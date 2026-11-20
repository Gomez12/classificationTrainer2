"""Verify XML ranking scope before semantic scoring."""

from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from runtime.catalog import Catalog
from runtime.ingest import Product
from runtime.retrieval import ProductSearch
from runtime.xml_context_search import XMLContextSearch


EVIDENCE = ("Name: Door hardware | Description: Complete zinc window latch supplied with two screws "
            "| Specification 1: A group includes hydraulic fittings | Material: zinc")


class XMLContextSearchTests(TestCase):
    @classmethod
    def setUpClass(cls):
        path, = (Path(__file__).resolve().parents[1] / "resources").glob("ezbase-*.json.gz")
        cls.search = XMLContextSearch(ProductSearch(Catalog(path)), "xml_rank_article_fields")

    def test_xml_archive_ranks_without_group_specification_but_keeps_group_title(self):
        article = Product("items.zip!member.xml", "article:1", "DEMO", None, EVIDENCE, "en")
        with patch.object(self.search.focused, "retrieve", return_value=[]) as focused:
            self.search.retrieve_product(article, 8)
        focused.assert_called_once_with(
            "Name: Door hardware | Description: Complete zinc window latch supplied with two screws | Material: zinc",
            8, "en",
        )

    def test_ordinary_input_keeps_baseline_search_despite_numbered_label(self):
        article = Product("items.tsv", "row:2", "DEMO", None, EVIDENCE, "en")
        with patch.object(self.search.baseline, "retrieve", return_value=[]) as baseline:
            self.search.retrieve_product(article, 8)
        baseline.assert_called_once_with(EVIDENCE, 8, "en")
