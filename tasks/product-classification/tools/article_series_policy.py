"""Apply article-specific evidence handling only to records with series context."""

from article_field_retrieval import ArticleFieldSearch, series_scope
from explicit_review import ExplicitReview


SEARCH_MODE = "article_series_scope"


class ArticleSeriesSearch:
    def __init__(self, lexical):
        self.lexical = lexical
        self.article = ArticleFieldSearch(lexical, "article_fields_only")

    def retrieve(self, evidence, limit, language):
        method = self.article if series_scope(evidence)["series_context"] else self.lexical
        return method.retrieve(evidence, limit, language)


class ArticleSeriesReview:
    def __init__(self):
        self.review = ExplicitReview()

    def choose(self, product):
        if series_scope(product.evidence)["series_context"]:
            return self.review.choose(product)
        return None
