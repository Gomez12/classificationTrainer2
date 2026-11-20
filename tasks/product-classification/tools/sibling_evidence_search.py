"""Reserve a shortlist position for a clearly supported catalog sibling."""

from functools import lru_cache

from role_retrieval import product_fields, words
from xml_context_search import XMLContextSearch


SIBLING_EVIDENCE_MODE = "sibling_evidence_reserve"


class SiblingEvidenceSearch(XMLContextSearch):
    def __init__(self, catalog, lexical):
        super().__init__(lexical, "xml_rank_article_fields")
        self.catalog = catalog
        self.applied = False

    @lru_cache(maxsize=8192)
    def label_terms(self, leaf, locale):
        return frozenset(words(self.catalog.nodes[leaf].get(locale, "")))

    def retrieve_product(self, product, limit):
        self.applied = False
        ranked = super().retrieve_product(product, max(48, limit))
        original = ranked[:limit]
        if limit < 4 or len(ranked) <= limit:
            return original
        locale = self.catalog.language(product.language)
        if product.language == "und" or not locale:
            return original
        name, description, properties = product_fields(product.evidence)
        article = set(words(f"{name} {description}"))
        supplied = article | set(words(properties))
        if not article:
            return original
        leaders = {}
        for leaf, _ in original[:-2]:
            leaders.setdefault(leaf.rsplit("/", 1)[0], leaf)
        original_ids = {leaf for leaf, _ in original}
        choices = []
        for leaf, score in ranked[limit:]:
            family = leaf.rsplit("/", 1)[0]
            if family not in leaders:
                continue
            reference = self.label_terms(leaders[family], locale)
            alternative = self.label_terms(leaf, locale)
            if not reference & alternative & article:
                continue
            supported = (alternative - reference) & supplied
            if not supported or (reference - alternative) & supplied:
                continue
            if any(self.label_terms(item, locale) == alternative
                   for item in original_ids if item.rsplit("/", 1)[0] == family):
                continue
            information = sum(self.baseline.lexical.index.get(token, (None, 0.0))[1]
                              for token in sorted(supported))
            if information >= 3.0:
                choices.append((information, score, leaf))
        if not choices:
            return original
        choices.sort(key=lambda item: (-item[0], -item[1], item[2]))
        if len(choices) > 1 and choices[0][0] == choices[1][0]:
            return original
        self.applied = True
        return original[:-1] + [(choices[0][2], original[-1][1])]
