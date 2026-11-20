"""Expose the measured role-character ranking through the product runtime."""

from types import SimpleNamespace

from role_retrieval import RoleRetrieval


class ProductRoleSearch:
    def __init__(self, catalog, lexical):
        self.baseline = SimpleNamespace(lexical=lexical)
        self.roles = RoleRetrieval(catalog, lexical, "role_chars_fused")

    def retrieve_product(self, product, limit):
        return self.roles.retrieve(product.evidence, limit, product.language)
