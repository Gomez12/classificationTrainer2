"""Use article-field weights while preserving the sealed powered-tool paths."""

from article_field_retrieval import ArticleFieldSearch
from machine_function_search import MachineFunctionSearch
from product_names import named_fields


WEIGHTED_ARTICLE_MODES = {"weighted_article_sealed", "weighted_article_blend", "weighted_article_reserve"}


class WeightedArticleSearch(MachineFunctionSearch):
    def __init__(self, catalog, lexical, mode):
        super().__init__(catalog, lexical)
        self.mode = mode
        self.article_fields = ArticleFieldSearch(lexical, "article_fields_weighted")

    def retrieve_product(self, product, limit):
        names, descriptions = named_fields(product.evidence)
        if not (names or descriptions) or self.query(product) or self.supported_leaf(product):
            return super().retrieve_product(product, limit)
        if self.mode == "weighted_article_sealed":
            return self.article_fields.retrieve(product.evidence, limit, product.language)
        pool = min(72, max(32, limit * 2))
        original = super().retrieve_product(product, pool)
        weighted = self.article_fields.retrieve(product.evidence, pool, product.language)
        if not original or not weighted:
            return (original or weighted)[:limit]
        if self.mode == "weighted_article_blend":
            source = {leaf: value / original[0][1] for leaf, value in original}
            revisions = {leaf: value / weighted[0][1] for leaf, value in weighted}
            scale = original[0][1]
            fused = {leaf: scale * (0.42 * source.get(leaf, 0.0) + 0.58 * revisions.get(leaf, 0.0))
                     for leaf in source.keys() | revisions.keys()}
            return sorted(fused.items(), key=lambda item: (-item[1], item[0]))[:limit]
        incumbent = original[:limit]
        known = {leaf for leaf, _ in incumbent}
        alternatives = [leaf for leaf, _ in weighted if leaf not in known][:min(2, limit // 4)]
        if not alternatives or len(incumbent) < limit:
            return incumbent
        tail = incumbent[-len(alternatives):]
        return incumbent[:-len(alternatives)] + [(leaf, value) for leaf, (_, value) in zip(alternatives, tail)]
