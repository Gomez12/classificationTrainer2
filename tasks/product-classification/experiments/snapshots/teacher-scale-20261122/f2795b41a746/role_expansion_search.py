"""Append independently retrieved article candidates to the sealed shortlist."""

from role_retrieval import RoleRetrieval


ROLE_EXPANSION_MODE = "source_role_expanded"
REFERENCE_WIDTH = 8
EXPANDED_WIDTH = 10


def role_additions(original, roles, count):
    known = set(original)
    return [leaf for leaf, _ in roles if leaf not in known][:count]


class RoleExpansionSearch:
    def __init__(self, catalog, lexical):
        self.lexical = lexical
        self.roles = RoleRetrieval(catalog, lexical, "role_chars")

    def attach(self, sealed_search):
        original = sealed_search.retrieve_product

        def retrieve(product, limit):
            baseline = original(product, min(limit, REFERENCE_WIDTH))
            if limit != EXPANDED_WIDTH or len(baseline) != REFERENCE_WIDTH:
                return baseline
            paths = [leaf for leaf, _ in baseline]
            roles = self.roles.rank(product.evidence, product.language)
            extra = role_additions(paths, roles, limit - REFERENCE_WIDTH)
            return baseline + [(leaf, baseline[-1][1]) for leaf in extra]

        sealed_search.retrieve_product = retrieve
        return sealed_search
