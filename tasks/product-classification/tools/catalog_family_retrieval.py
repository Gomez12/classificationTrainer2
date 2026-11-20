"""Nominate leaf options through an independent search of official family names."""

from collections import defaultdict
from functools import lru_cache
from types import SimpleNamespace

from role_retrieval import RoleRetrieval, product_fields
from xml_context_search import XMLContextSearch


CATALOG_FAMILY_MODES = {"catalog_family_reserve", "catalog_family_blend"}


class CatalogFamilyRetrieval(XMLContextSearch):
    def __init__(self, catalog, lexical, mode):
        if mode not in CATALOG_FAMILY_MODES:
            raise ValueError(f"Unknown catalog family policy: {mode}")
        super().__init__(lexical, "xml_rank_article_fields")
        self.mode, self.lexical = mode, lexical
        families = tuple(sorted({path.rsplit("/", 1)[0] for path in catalog.leaves}))
        self.catalog_size = len(catalog.leaves)
        self.families = RoleRetrieval(SimpleNamespace(leaves=families, nodes=catalog.nodes), lexical, "role_chars")

    @lru_cache(maxsize=512)
    def views(self, product):
        original = super().retrieve_product(product, 48)
        name, description, traits = product_fields(product.evidence)
        if not original or not (name or description):
            return original, (), {}
        families = self.families.rank(product.evidence, product.language)[:7]
        if not families:
            return original, (), {}
        best = families[0][1]
        selected = [(family, score / best) for family, score in families if score >= 0.6 * best]
        ranked = self.lexical.retrieve(" ".join((name, description, traits)), self.catalog_size, product.language)
        if not ranked:
            return original, (), {}
        strength = ranked[0][1]
        allowed = dict(selected)
        nominees = defaultdict(list)
        for leaf, score in ranked:
            family = leaf.rsplit("/", 1)[0]
            if family in allowed and score >= 0.12 * strength and len(nominees[family]) < 2:
                nominees[family].append((leaf, score / strength))
        return original, selected, nominees

    def retrieve_product(self, product, limit):
        original, families, nominees = self.views(product)
        if not nominees or limit < 4:
            return original[:limit]
        if self.mode == "catalog_family_blend":
            scores = dict(original)
            original_strength = original[0][1]
            for family, support in families:
                for leaf, affinity in nominees.get(family, ()):
                    score = scores.get(leaf, 0.58 * original_strength * affinity)
                    scores[leaf] = score + 0.24 * original_strength * support * affinity
            return sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:limit]

        keep = (3 * limit + 3) // 4
        if len(original) <= keep:
            return original[:limit]
        head = original[:keep]
        seen = {leaf for leaf, _ in head}
        tail = []
        for family, _ in families:
            for leaf, _ in nominees.get(family, ()):
                if leaf in seen:
                    continue
                tail.append((leaf, original[min(keep + len(tail), len(original) - 1)][1]))
                seen.add(leaf)
                break
            if len(head) + len(tail) == limit:
                break
        return (head + tail + [(leaf, score) for leaf, score in original if leaf not in seen])[:limit]
