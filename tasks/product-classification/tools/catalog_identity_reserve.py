"""Nominate one uniquely named leaf corroborated by an independent article field."""

from collections import defaultdict
from functools import lru_cache
import re

from cross_field_catalog import REFERENCE
from legacy_article_search import LegacyArticleSearch
from product_names import named_fields, normalized_name


CATALOG_IDENTITY_MODES = {"catalog_identity_reserve", "catalog_identity_third"}
ROLE_SUFFIX = re.compile(r"[,;:(]")
WORD = re.compile(r"[^\W_]+")


def words(value):
    return WORD.findall(normalized_name(value))


class CatalogIdentityReserve(LegacyArticleSearch):
    def __init__(self, catalog, lexical, mode):
        super().__init__(lexical, "legacy_article_confirmed")
        if mode not in CATALOG_IDENTITY_MODES:
            raise ValueError(f"Unknown catalog identity mode: {mode}")
        self.insert_third = mode == "catalog_identity_third"
        self.labels = defaultdict(lambda: defaultdict(set))
        for path in catalog.leaves:
            for locale, label in catalog.nodes[path].items():
                phrase = tuple(words(label))
                if len(phrase) > 1 or (phrase and len(phrase[0]) >= 6):
                    self.labels[locale.split("-", 1)[0]][phrase].add(path)

    @lru_cache(maxsize=1024)
    def article_identity(self, evidence, language):
        titles, descriptions = named_fields(evidence)
        if len(titles) != 1 or not descriptions:
            return None
        title, = titles
        if any(REFERENCE.search(text[:200]) for text in titles | descriptions):
            return None
        locale = language.split("-", 1)[0]
        indexes = (self.labels[locale],) if locale in self.labels else self.labels.values()
        role = ROLE_SUFFIX.split(title, maxsplit=1)[0]
        for value in dict.fromkeys((title, role)):
            phrase = tuple(words(value))
            found = set().union(*(index.get(phrase, ()) for index in indexes))
            if not found:
                continue
            if len(found) != 1:
                return None
            confirmed = False
            for description in descriptions:
                tokens = words(description)[:20]
                if tuple(tokens) == phrase:
                    continue
                confirmed |= any(tuple(tokens[start:start + len(phrase)]) == phrase
                                 for start in range(min(5, len(tokens))))
            return next(iter(found)) if confirmed else None
        return None

    def retrieve_product(self, product, limit):
        original = super().retrieve_product(product, limit)
        if limit < 4 or len(original) != limit or self.query(product) is not None:
            return original
        named = self.article_identity(product.evidence, product.language)
        if not named or named in dict(original):
            return original
        prior = original[:-1]
        index = 2 if self.insert_third else len(prior)
        score = original[index][1]
        return prior[:index] + [(named, score)] + prior[index:]
