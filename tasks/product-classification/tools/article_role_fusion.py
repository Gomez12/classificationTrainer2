"""Use the measured character and lexical ranking in the semantic trial."""

from legacy_article_search import LegacyArticleSearch
from role_retrieval import RoleRetrieval


ARTICLE_ROLE_FUSION_MODE = "article_role_fusion"
ARTICLE_ROLE_RESERVES = {
    "article_role_reserve_two": (2, None),
    "article_role_reserve_four": (4, None),
    "article_role_reserve_middle": (2, 3),
}


class ArticleRoleFusion(LegacyArticleSearch):
    def __init__(self, catalog, lexical, reserve=0, insertion=None):
        super().__init__(lexical, "legacy_article_confirmed")
        self.roles = RoleRetrieval(catalog, lexical, "role_chars_fused")
        self.reserve = reserve
        self.insertion = insertion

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
        proposed = [(path, score) for path, (_, score) in zip(additions, original[keep:], strict=True)]
        position = keep if self.insertion is None else min(keep, self.insertion)
        return original[:position] + proposed + original[position:keep]
