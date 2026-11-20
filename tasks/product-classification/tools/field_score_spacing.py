"""Use the original score spacing with the fused field ranking."""

from field_rank_fusion import FieldRankFusion
from xml_context_search import XMLContextSearch


class FieldScoreSpacing(FieldRankFusion):
    def __init__(self, lexical):
        super().__init__(lexical, "field_rank_fusion")
        self.original = XMLContextSearch(lexical, "xml_rank_article_fields")

    def retrieve_product(self, product, limit):
        fused = super().retrieve_product(product, limit)
        if not fused:
            return fused
        original = self.original.retrieve_product(product, limit)
        tail = len(original) - 1
        return [(leaf, original[min(rank, tail)][1])
                for rank, (leaf, _) in enumerate(fused)]
