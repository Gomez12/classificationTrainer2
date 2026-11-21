"""Offer a strong alternative article-role match for localized product data."""

from machine_function_search import MachineFunctionSearch
from product_names import named_fields
from role_retrieval import RoleRetrieval, words


LOCALIZED_ROLE_MODES = {"localized_role_first": 1, "localized_role_front": 3}


class LocalizedRoleReserve(MachineFunctionSearch):
    def __init__(self, catalog, lexical, mode):
        super().__init__(catalog, lexical)
        self.roles = RoleRetrieval(catalog, lexical, "role_chars")
        self.maximum_rank = LOCALIZED_ROLE_MODES[mode]

    def retrieve_product(self, product, limit):
        original = super().retrieve_product(product, limit)
        if (len(original) != limit or limit < 8 or product.language.split("-")[0] != "nl"
                or self.query(product) or self.supported_leaf(product)):
            return original
        titles, descriptions = named_fields(product.evidence)
        if len(titles) != 1 or not descriptions or len(words(next(iter(titles)))) < 2:
            return original
        alternatives = self.roles.rank(product.evidence, product.language)
        if not alternatives:
            return original
        known = {leaf for leaf, _ in original}
        lead = alternatives[0][1]
        candidate = next((leaf for leaf, score in alternatives[:self.maximum_rank]
                          if leaf not in known and score >= 0.92 * lead), None)
        if candidate is None:
            return original
        return original[:-1] + [(candidate, original[-1][1])]
