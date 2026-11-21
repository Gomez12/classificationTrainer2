"""Find a single official product label backed by separate identified fields."""

from collections import defaultdict
from functools import lru_cache

from cross_field_catalog import REFERENCE
from product_names import named_fields
from role_retrieval import words


class FullLabelSupport:
    def __init__(self, catalog):
        self.labels = defaultdict(set)
        for leaf in catalog.leaves:
            for label in catalog.nodes[leaf].values():
                phrase = tuple(words(label))
                if len(phrase) > 1 or (phrase and len(phrase[0]) >= 6):
                    self.labels[phrase].add(leaf)

    def matches(self, text, offsets):
        terms = words(text)[:32]
        return {tuple(terms[offset:offset + size]) for offset in range(min(offsets, len(terms)))
                for size in range(1, min(10, len(terms) - offset) + 1)
                if tuple(terms[offset:offset + size]) in self.labels}

    @lru_cache(maxsize=1024)
    def choose(self, evidence):
        titles, descriptions = named_fields(evidence)
        if len(titles) != 1 or not descriptions:
            return None
        title, = titles
        if REFERENCE.search(title):
            return None
        name_matches = self.matches(title, 2)
        if not name_matches:
            return None
        confirmed = set()
        for description in descriptions - titles:
            if not REFERENCE.search(description):
                confirmed.update(self.matches(description, 8) & name_matches)
        if not confirmed:
            return None
        longest = max(map(len, confirmed))
        leaves = set().union(*(self.labels[phrase] for phrase in confirmed if len(phrase) == longest))
        return next(iter(leaves)) if len(leaves) == 1 else None
