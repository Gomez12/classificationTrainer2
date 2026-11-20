"""Combine independently ranked seller evidence using reciprocal ranks."""

from collections import Counter, defaultdict
from functools import lru_cache

from field_reserve_retrieval import selected_fields
from xml_context_search import XMLContextSearch


FIELD_FUSION_MODES = {"field_rank_fusion", "field_rank_corroboration"}
WEIGHTS = {"title": 0.8, "description": 1.15, "property": 0.35}


class FieldRankFusion(XMLContextSearch):
    def __init__(self, lexical, mode):
        super().__init__(lexical, "xml_rank_article_fields")
        self.lexical = lexical
        self.corroboration = mode == "field_rank_corroboration"

    @lru_cache(maxsize=512)
    def complete_ranking(self, product):
        original = super().retrieve_product(product, 48)
        fields = selected_fields(product.evidence)
        if not fields or not original:
            return original
        scores = Counter({leaf: 1.5 / (7 + rank)
                          for rank, (leaf, _) in enumerate(original, 1)})
        field_scores = Counter()
        evidence = defaultdict(set)
        seen_fields = set()
        for field in ("description", "title", "property"):
            text = fields.get(field, "").strip()
            if not text or text.casefold() in seen_fields:
                continue
            seen_fields.add(text.casefold())
            for rank, (leaf, _) in enumerate(self.lexical.retrieve(text, 32, product.language), 1):
                field_scores[leaf] += WEIGHTS[field] / (7 + rank)
                if rank <= 16:
                    evidence[leaf].add(field)
        scores.update({leaf: gain for leaf, gain in field_scores.items()
                       if not self.corroboration or len(evidence[leaf]) >= 2})
        scale = original[0][1] / max(scores.values())
        order = sorted(scores, key=lambda leaf: (-scores[leaf], leaf))
        return [(leaf, scores[leaf] * scale) for leaf in order]

    def retrieve_product(self, product, limit):
        return self.complete_ranking(product)[:limit]
