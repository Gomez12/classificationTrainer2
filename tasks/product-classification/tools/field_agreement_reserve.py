"""Test a catalog choice independently supported by two article fields."""

from functools import lru_cache

from field_reserve_retrieval import selected_fields
from legacy_article_search import LegacyArticleSearch
from role_retrieval import words


FIELD_AGREEMENT_MODE = "independent_field_agreement_reserve"


class FieldAgreementReserve(LegacyArticleSearch):
    def __init__(self, lexical):
        super().__init__(lexical, "legacy_article_confirmed")

    @lru_cache(maxsize=2048)
    def agreed_leaf(self, title, description, language):
        first, second = set(words(title)), set(words(description))
        if len(first) < 2 or len(second) < 2 or first == second:
            return None

        def order(value):
            return {leaf: position for position, (leaf, _) in
                    enumerate(self.baseline.lexical.retrieve(value, 6, language), 1)}

        title_order = order(title)
        description_order = order(description)
        common = title_order.keys() & description_order.keys()
        votes = sorted((max(title_order[leaf], description_order[leaf]),
                        title_order[leaf] + description_order[leaf], leaf) for leaf in common)
        if not votes or votes[0][0] > 4 or (len(votes) > 1 and votes[0][:2] == votes[1][:2]):
            return None
        return votes[0][2]

    def retrieve_product(self, product, limit):
        original = super().retrieve_product(product, limit)
        if limit < 6 or len(original) != limit:
            return original
        fields = selected_fields(product.evidence)
        if "title" in fields and "description" in fields:
            candidate = self.agreed_leaf(fields["title"], fields["description"], product.language)
            if candidate and candidate not in {leaf for leaf, _ in original}:
                return original[:-1] + [(candidate, original[-1][1])]
        return original
