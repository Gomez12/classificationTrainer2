"""Compare the weight of independent XML properties against article text."""

from article_field_retrieval import ArticleFieldSearch
from product_names import DESCRIPTION_FIELDS, TITLE_FIELDS
from xml_context_evidence import METADATA, NUMBERED_SPECIFICATION, has_distinct_xml_article
from xml_context_search import XMLContextSearch


XML_PROPERTY_MODES = {"xml_rank_article_text", "xml_rank_light_properties"}


def article_evidence(evidence, include_properties):
    fields = []
    for item in evidence.split(" | "):
        key, separator, value = item.partition(": ")
        if not separator or not value:
            continue
        name = key.strip().casefold()
        if name in TITLE_FIELDS | DESCRIPTION_FIELDS:
            fields.append(item)
        elif include_properties and name not in METADATA and not NUMBERED_SPECIFICATION.fullmatch(name):
            fields.append(f"Specification: {value}")
    return " | ".join(fields)


class XMLArticleProperties(XMLContextSearch):
    def __init__(self, lexical, mode):
        if mode not in XML_PROPERTY_MODES:
            raise ValueError(f"Unknown XML article property mode: {mode}")
        super().__init__(lexical, "xml_rank_article_fields")
        self.include_properties = mode == "xml_rank_light_properties"
        self.text_search = ArticleFieldSearch(lexical, "article_fields_weighted")

    def retrieve_product(self, product, limit):
        if not has_distinct_xml_article(product):
            return super().retrieve_product(product, limit)
        query = article_evidence(product.evidence, self.include_properties)
        return self.text_search.retrieve(query, limit, product.language)
