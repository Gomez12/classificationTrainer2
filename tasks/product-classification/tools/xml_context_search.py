"""Rank XML catalog candidates from article fields and independent group titles."""

from article_field_retrieval import ArticleFieldSearch
from article_series_policy import ArticleSeriesSearch
from product_names import TITLE_FIELDS
from xml_context_evidence import NUMBERED_SPECIFICATION, has_distinct_xml_article


XML_SEARCH_MODES = {"xml_rank_article_fields", "xml_rank_description_primary"}


def article_query(evidence, description_primary):
    selected = []
    for piece in evidence.split(" | "):
        label, separator, value = piece.partition(": ")
        name = label.casefold().strip()
        if NUMBERED_SPECIFICATION.fullmatch(name):
            continue
        if description_primary and separator and name in TITLE_FIELDS:
            selected.append(f"Group name: {value}")
        else:
            selected.append(piece)
    return " | ".join(selected)


class XMLContextSearch:
    def __init__(self, lexical, mode):
        if mode not in XML_SEARCH_MODES:
            raise ValueError(f"Unknown XML ranking mode: {mode}")
        self.baseline = ArticleSeriesSearch(lexical)
        self.focused = ArticleFieldSearch(lexical, "article_fields_only")
        self.description_primary = mode == "xml_rank_description_primary"

    def retrieve(self, evidence, limit, language):
        return self.baseline.retrieve(evidence, limit, language)

    def retrieve_product(self, product, limit):
        if not has_distinct_xml_article(product):
            return self.retrieve(product.evidence, limit, product.language)
        return self.focused.retrieve(article_query(product.evidence, self.description_primary), limit, product.language)
