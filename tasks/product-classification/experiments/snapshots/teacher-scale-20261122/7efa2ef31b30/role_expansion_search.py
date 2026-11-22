"""Append independently retrieved article candidates to the sealed shortlist."""

from role_retrieval import RoleRetrieval


ROLE_EXPANSION_MODE = "source_role_expanded"
ROLE_REVIEW_MODE = "source_role_review"
REFERENCE_WIDTH = 8
EXPANDED_WIDTH = 10


def role_additions(original, roles, count):
    known = set(original)
    return [leaf for leaf, _ in roles if leaf not in known][:count]


class RoleExpansionSearch:
    def __init__(self, catalog, lexical, mode):
        self.lexical = lexical
        self.mode = mode
        self.roles = RoleRetrieval(catalog, lexical, "role_chars")

    def attach(self, sealed_search):
        original = sealed_search.retrieve_product

        def retrieve(product, limit):
            baseline = original(product, min(limit, REFERENCE_WIDTH))
            target = REFERENCE_WIDTH if self.mode == ROLE_REVIEW_MODE else EXPANDED_WIDTH
            if limit != target or len(baseline) != REFERENCE_WIDTH:
                return baseline
            paths = [leaf for leaf, _ in baseline]
            roles = self.roles.rank(product.evidence, product.language)
            extra = [(leaf, baseline[-1][1]) for leaf in
                     role_additions(paths, roles, EXPANDED_WIDTH - REFERENCE_WIDTH)]
            if self.mode == ROLE_REVIEW_MODE and extra:
                return baseline[:-len(extra)] + extra
            return baseline + extra

        sealed_search.retrieve_product = retrieve
        return sealed_search
