"""Use article-field weights while preserving the sealed powered-tool paths."""

from article_field_retrieval import ArticleFieldSearch
from machine_function_search import MachineFunctionSearch
from product_names import named_fields


WEIGHTED_ARTICLE_MODE = "weighted_article_sealed"


class WeightedArticleSearch(MachineFunctionSearch):
    def __init__(self, catalog, lexical):
        super().__init__(catalog, lexical)
        self.article_fields = ArticleFieldSearch(lexical, "article_fields_weighted")

    def retrieve_product(self, product, limit):
        names, descriptions = named_fields(product.evidence)
        if not (names or descriptions) or self.query(product) or self.supported_leaf(product):
            return super().retrieve_product(product, limit)
        return self.article_fields.retrieve(product.evidence, limit, product.language)
