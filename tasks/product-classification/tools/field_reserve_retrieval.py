"""Test catalog candidates retrieved independently from article source fields."""

from collections import Counter

from article_series_policy import ArticleSeriesSearch
from catalog_retrieval import REFERENCE_FIELDS
from product_names import DESCRIPTION_FIELDS, TITLE_FIELDS


FIELD_RESERVE_MODES = {"field_rank_reserve", "field_family_reserve"}
PROPERTY_FIELDS = {
    "kind", "type", "materiaal", "material", "werkstoff", "matière",
    "uitvoering", "variant", "ausführung", "exécution", "form", "vorm", "forme",
    "aandrijving", "alimentation", "antrieb", "power source", "afwerking", "finish",
    "montage", "installation", "bevestigingswijze", "geleverde uitvoering", "supplied variant",
    "gelieferte ausführung", "variante livrée", "leveringsregel", "delivery line", "ligne de livraison",
    "lieferposition",
}


def selected_fields(evidence):
    titles, descriptions, properties = [], [], []
    for piece in evidence.split(" | "):
        label, separator, value = piece.partition(": ")
        if not separator or not value.strip():
            continue
        name = label.strip().casefold()
        if name in TITLE_FIELDS:
            titles.append(value[:180])
        elif name in DESCRIPTION_FIELDS:
            descriptions.append(value[:300])
        elif name in PROPERTY_FIELDS and name not in REFERENCE_FIELDS:
            properties.append(value[:100])
    if not titles and not descriptions:
        return {}
    return {role: " ".join(dict.fromkeys(fields[:3])) for role, fields in
            (("title", titles), ("description", descriptions), ("property", properties)) if fields}


class FieldReserveSearch:
    """Preserve the leading deployed results and re-rank only reserved slots."""

    def __init__(self, lexical, mode):
        if mode not in FIELD_RESERVE_MODES:
            raise ValueError(f"Unknown field reserve mode: {mode}")
        self.lexical = lexical
        self.base = ArticleSeriesSearch(lexical)
        self.distinct_families = mode == "field_family_reserve"

    def retrieve(self, evidence, limit, language):
        fields = selected_fields(evidence)
        if not fields or limit < 4:
            return self.base.retrieve(evidence, limit, language)
        pool = max(limit * 2, 20)
        original = self.base.retrieve(evidence, pool, language)
        protected = (limit + 1) // 2
        if len(original) <= protected:
            return original[:limit]
        kept = original[:protected]
        observed = {path for path, _ in kept}
        used_families = {path.rsplit("/", 1)[0] for path in observed}
        votes = Counter()
        weights = {"title": 1.0, "description": 0.95, "property": 0.45}
        for role, text in fields.items():
            ranked = self.lexical.retrieve(text, pool, language)
            for rank, (path, _) in enumerate(ranked, 1):
                votes[path] += weights[role] / (5 + rank)
        for rank, (path, _) in enumerate(original, 1):
            votes[path] += 0.55 / (5 + rank)
        tail = []
        for path in sorted(votes, key=lambda item: (-votes[item], item)):
            family = path.rsplit("/", 1)[0]
            if path in observed or (self.distinct_families and family in used_families):
                continue
            observed.add(path)
            used_families.add(family)
            score = original[min(protected + len(tail), len(original) - 1)][1]
            tail.append((path, score))
            if len(kept) + len(tail) == limit:
                break
        return (kept + tail + [(path, score) for path, score in original if path not in observed])[:limit]
