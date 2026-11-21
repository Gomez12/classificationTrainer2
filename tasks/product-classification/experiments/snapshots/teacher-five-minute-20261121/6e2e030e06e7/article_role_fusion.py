"""Use the measured character and lexical ranking in the semantic trial."""

from legacy_article_search import LegacyArticleSearch
from role_retrieval import RoleRetrieval


ARTICLE_ROLE_FUSION_MODE = "article_role_fusion"


class ArticleRoleFusion(LegacyArticleSearch):
    def __init__(self, catalog, lexical):
        super().__init__(lexical, "legacy_article_confirmed")
        self.roles = RoleRetrieval(catalog, lexical, "role_chars_fused")

    def retrieve_product(self, product, limit):
        return self.roles.retrieve(product.evidence, limit, product.language)
