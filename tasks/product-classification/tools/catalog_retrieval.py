"""Compare or combine broad catalog retrieval views within one shortlist."""

from collections import defaultdict


TITLE_FIELDS = {"name", "naam", "articlename", "productname", "productnaam", "designation", "désignation"}
REFERENCE_FIELDS = {"compatibiliteit", "compatibility", "compatibilité", "kompatibilität"}
SOURCE_FIELDS = {"brand", "merk", "collection", "collectie", "color", "kleur", "couleur", "farbe"}
MODES = {"baseline", "fuzzy", "fused", "role_fused"}


def focused_evidence(evidence):
    title, other = [], []
    for field in evidence.split(" | "):
        key, separator, value = field.partition(": ")
        name = key.casefold()
        if separator and name in TITLE_FIELDS:
            title.append(value)
        elif name not in REFERENCE_FIELDS | SOURCE_FIELDS:
            other.append(value if separator else field)
    return " ".join(title + other) if title else evidence


class CatalogRetrieval:
    def __init__(self, catalog, lexical, mode):
        if mode not in MODES:
            raise ValueError(f"Unknown catalog retrieval view: {mode}")
        self.catalog = catalog
        self.lexical = lexical
        self.mode = mode
        if mode != "baseline":
            catalog.build_index(True)

    def retrieve(self, evidence, limit, language):
        if self.mode == "baseline":
            return self.lexical.retrieve(evidence, limit, language)
        if self.mode == "fuzzy":
            return self.catalog.retrieve(evidence, limit, fuzzy=True)
        pool = max(40, limit * 3)
        a = self.lexical.retrieve(evidence, pool, language)
        b = self.catalog.retrieve(evidence, pool, fuzzy=True)
        rankings = [(a, 1.0), (b, 1.0)]
        if self.mode == "role_fused":
            view = focused_evidence(evidence)
            rankings.append((self.lexical.retrieve(view, pool, language), 0.65))
        totals = defaultdict(float)
        for candidates, weight in rankings:
            for position, (leaf, _) in enumerate(candidates, 1):
                totals[leaf] += weight / (9 + position)
        if not totals:
            return []
        maximum = max(totals.values())
        strength = a[0][1] if a else b[0][1]
        return [(leaf, score / maximum * strength)
                for leaf, score in sorted(totals.items(), key=lambda item: (-item[1], item[0]))[:limit]]
