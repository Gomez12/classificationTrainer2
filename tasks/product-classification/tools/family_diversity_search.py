"""Offer close competing catalog families in redundant shortlist tail slots."""

from collections import Counter
from functools import lru_cache

from machine_function_search import MachineFunctionSearch


FAMILY_DIVERSITY_SLOTS = {"family_diversity_one": 1, "family_diversity_two": 2, "family_diversity_extra": 1}


def family(path):
    return path.rsplit("/", 1)[0]


class FamilyDiversitySearch(MachineFunctionSearch):
    def __init__(self, catalog, lexical, mode):
        super().__init__(catalog, lexical)
        self.slots = FAMILY_DIVERSITY_SLOTS[mode]
        self.extra = mode == "family_diversity_extra"

    @lru_cache(maxsize=512)
    def alternatives(self, product):
        return super().retrieve_product(product, 24)

    def retrieve_product(self, product, limit):
        width = min(limit, 8) if self.extra else limit
        original = super().retrieve_product(product, width)
        if (width != 8 or len(original) != width or self.query(product) is not None
                or self.supported_leaf(product) is not None):
            return original
        families = [family(path) for path, _ in original]
        counts = Counter(families)
        positions = []
        for index in range(width - 1, 3, -1):
            group = families[index]
            if counts[group] > 2:
                positions.append(index)
                counts[group] -= 1
            if len(positions) == self.slots:
                break
        if not positions:
            return original
        known = set(families)
        threshold = 0.70 * original[-1][1]
        alternatives = []
        for path, score in self.alternatives(product):
            group = family(path)
            if score < threshold:
                break
            if group not in known:
                known.add(group)
                alternatives.append(path)
                if len(alternatives) == len(positions):
                    break
        if self.extra:
            return original + [(path, original[-1][1]) for path in alternatives[:max(0, limit - width)]]
        revised = list(original)
        for index, path in zip(sorted(positions), alternatives):
            revised[index] = path, original[index][1]
        return revised
