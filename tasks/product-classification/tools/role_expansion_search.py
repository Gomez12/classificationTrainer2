"""Append independently retrieved article candidates to the sealed shortlist."""

from role_retrieval import RoleRetrieval


ROLE_EXPANSION_MODE = "source_role_expanded"
ROLE_REPLACEMENT_MODE = "source_role_top_eight"
ROLE_REVIEW_MODE = "source_role_review"
ROLE_AGREEMENT_MODE = "source_role_review_agreement"
REVIEW_MODES = {ROLE_REVIEW_MODE, ROLE_AGREEMENT_MODE}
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

    def attach(self, sealed_search, *, training_tail=False):
        original = sealed_search.retrieve_product

        def retrieve(product, limit):
            baseline = original(product, min(limit, REFERENCE_WIDTH))
            target = REFERENCE_WIDTH if self.mode in REVIEW_MODES | {ROLE_REPLACEMENT_MODE} else EXPANDED_WIDTH
            if training_tail and self.mode == ROLE_REPLACEMENT_MODE and limit > target:
                roles = self.roles.rank(product.evidence, product.language)
                floor = baseline[-1][1] if baseline else 0.0
                return [(leaf, floor) for leaf, _ in roles[:limit]]
            if limit != target or len(baseline) != REFERENCE_WIDTH:
                return baseline
            paths = [leaf for leaf, _ in baseline]
            roles = self.roles.rank(product.evidence, product.language)
            if self.mode == ROLE_REPLACEMENT_MODE and len(roles) >= REFERENCE_WIDTH:
                # Preserve the sealed positional lexical prior for this controlled comparison.
                return [(leaf, score) for (leaf, _), (_, score) in zip(
                    roles[:REFERENCE_WIDTH], baseline, strict=True)]
            if self.mode == ROLE_REPLACEMENT_MODE:
                return baseline
            extra = [(leaf, baseline[-1][1]) for leaf in
                     role_additions(paths, roles, EXPANDED_WIDTH - REFERENCE_WIDTH)]
            if extra and self.mode in REVIEW_MODES:
                retained = baseline[:-len(extra)]
                if self.mode == ROLE_AGREEMENT_MODE:
                    return retained[:1] + extra + retained[1:]
                return retained + extra
            return baseline + extra

        sealed_search.retrieve_product = retrieve
        return sealed_search
