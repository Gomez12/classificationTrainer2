"""Rank a catalog leaf first when independent XML article fields corroborate it."""

from cross_field_catalog import CrossFieldCatalog
from xml_context_evidence import has_distinct_xml_article
from xml_context_search import XMLContextSearch, article_query


XML_CORROBORATED_MODE = "xml_rank_corroborated_name"


class XMLCorroboratedSearch(XMLContextSearch):
    def __init__(self, catalog, lexical):
        super().__init__(lexical, "xml_rank_article_fields")
        self.phrases = CrossFieldCatalog(catalog, lexical)

    def retrieve_product(self, product, limit):
        ranked = super().retrieve_product(product, limit)
        if not ranked or not has_distinct_xml_article(product):
            return ranked
        evidence = article_query(product.evidence, description_primary=False)
        leaders = self.phrases.corroborated(evidence)
        if len(leaders) != 1 or leaders[0] == ranked[0][0]:
            return ranked
        leaf, = leaders
        paths = [leaf, *(path for path, _ in ranked if path != leaf)]
        return [(path, score) for path, (_, score) in zip(paths, ranked)]
