"""Use the measured character and lexical ranking in the semantic trial."""

from legacy_article_search import LegacyArticleSearch
from role_retrieval import RoleRetrieval


ARTICLE_ROLE_FUSION_MODE = "article_role_fusion"
ARTICLE_ROLE_RESERVES = {"article_role_reserve_two": 2, "article_role_reserve_four": 4}


class ArticleRoleFusion(LegacyArticleSearch):
    def __init__(self, catalog, lexical, reserve=0):
        super().__init__(lexical, "legacy_article_confirmed")
        self.roles = RoleRetrieval(catalog, lexical, "role_chars_fused")
        self.reserve = reserve

    def retrieve_product(self, product, limit):
        if not self.reserve:
            return self.roles.retrieve(product.evidence, limit, product.language)
        original = super().retrieve_product(product, limit)
        if len(original) != limit or limit < 2 * self.reserve or self.query(product) is not None:
            return original
        fused = self.roles.retrieve(product.evidence, min(limit, 2 * self.reserve), product.language)
        existing = {path for path, _ in original}
        additions = [path for path, _ in fused if path not in existing][:self.reserve]
        if not additions:
            return original
        keep = limit - len(additions)
        return original[:keep] + [(path, score) for path, (_, score) in zip(additions, original[keep:], strict=True)]
