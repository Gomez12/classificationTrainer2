"""Test how source field provenance changes lexical catalog ranking."""

from collections import Counter
from importlib import import_module

from product_names import DESCRIPTION_FIELDS, TITLE_FIELDS


ARTICLE_FIELD_MODES = {"article_fields_only", "article_fields_weighted"}
CONTEXT_FIELDS = {
    "brand", "merk", "marque", "marke", "kind", "type", "category", "categorie", "catégorie",
    "collection", "collectie", "kategorie", "specificationheader", "specificationfooter", "suppliername",
    "specification", "specificatie",
}
SERIES_FIELDS = {"specificationheader", "specificationfooter"}


def series_scope(evidence):
    names = 0
    properties = 0
    background = 0
    for part in evidence.split(" | "):
        key, separator, value = part.partition(": ")
        if not separator or not value.strip():
            continue
        field = key.casefold().strip()
        if field in TITLE_FIELDS | DESCRIPTION_FIELDS:
            names += 1
        elif field in SERIES_FIELDS:
            background += len(value)
        elif field not in CONTEXT_FIELDS:
            properties += 1
    return {
        "series_context": bool(names and background),
        "series_and_variant_evidence": bool(background and (names >= 2 or (names and properties))),
    }


def field_queries(evidence, tokenize, context_weight):
    weights = {}
    trusted = False
    for part in evidence.split(" | "):
        key, separator, value = part.partition(": ")
        field = key.casefold().strip()
        if field in TITLE_FIELDS and separator:
            trusted = True
            importance, limit = 2.2, 18
        elif field in DESCRIPTION_FIELDS and separator:
            trusted = True
            importance, limit = 1.5, 24
        elif field in CONTEXT_FIELDS and separator:
            importance, limit = context_weight, 45
        else:
            importance, limit = 1.0, 16
        if importance:
            tokens = list(tokenize(value if separator else part))[:limit]
            for token in tokens:
                weights[token] = max(weights.get(token, 0.0), importance)
    return weights if trusted else {}


class ArticleFieldSearch:
    def __init__(self, lexical, mode):
        self.lexical = lexical
        self.context_weight = 0.28 if mode == "article_fields_weighted" else 0.0
        self.tokenize = import_module(type(lexical).__module__).evidence_terms

    def retrieve(self, evidence, limit, language):
        query = field_queries(evidence, self.tokenize, self.context_weight)
        if not query:
            return self.lexical.retrieve(evidence, limit, language)
        scores = Counter()
        language = language.split("-", 1)[0]
        for token, priority in query.items():
            strongest = {}
            terms = ((token, 1.0),) if token in self.lexical.index else ()
            for term, strength in (*terms, *self.lexical.variants(token)):
                postings, rarity = self.lexical.index[term]
                for position, tag, weight in postings:
                    key = position, tag
                    proximity = 1.10 if tag.split("-", 1)[0] == language else 1.0
                    score = priority * strength * weight * rarity * proximity
                    strongest[key] = max(score, strongest.get(key, 0.0))
            scores.update(strongest)
        best = {}
        for (position, _), value in scores.items():
            best[position] = max(value, best.get(position, 0.0))
        ranked = sorted(best.items(), key=lambda item: (-item[1], item[0]))[:limit]
        return [(self.lexical.leaves[position], score) for position, score in ranked]
