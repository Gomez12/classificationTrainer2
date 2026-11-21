"""Preserve leading candidates and reserve a slot for a corroborated assortment."""

from functools import lru_cache
import re

from legacy_article_search import LegacyArticleSearch
from product_names import DESCRIPTION_FIELDS, TITLE_FIELDS
from sold_configuration import PACKED, TOOLS_INCLUDED, UNSUPPLIED


PACKED_ARTICLE_MODE = "packed_article_reserve"
PACK_REFERENCE = re.compile(
    r"\b(?:assorti(?:ment|menten)|sortiment|satz|kit|set|coffret|"
    r"jeu de|[\w]{4,}(?:set|satz))\b", re.I,
)
DELIVERED = re.compile(
    r"\b(?:contient|contains|contenu|inclus|included|lieferumfang|beinhaltet|"
    r"contenu livré|geleverd met|inclusief|avec|mit|with)\b", re.I,
)
PIECE_COUNT = re.compile(r"\b(?:[2-9]|[1-9][0-9]+)\s*(?:pièces?|pcs|st(?:uks)?|stück|d[eé]lig|teilig)\b", re.I)
COMPATIBLE_ONLY = re.compile(
    r"\b(?:fits|compatible|option|voor|pour)\s+(?:(?:le|un|de|een|the|a)\s+)?"
    r"(?:kit|set|coffret|jeu|satz)\b", re.I,
)


def ordered_article_fields(evidence):
    values = {}
    for part in evidence.split(" | "):
        key, separator, value = part.partition(": ")
        key = key.casefold().strip()
        if separator and value and (key in TITLE_FIELDS | DESCRIPTION_FIELDS
                                    or key.startswith(("specification", "specificatie", "contenu", "delivery contents"))):
            values[key] = value[:480].strip()
    return tuple(dict.fromkeys(values.values()))


def supported_pack(evidence):
    fields = ordered_article_fields(evidence)
    if len(fields) < 2 or any(UNSUPPLIED.search(value) for value in fields):
        return False

    def refers(value):
        return bool(PACK_REFERENCE.search(value) and not COMPATIBLE_ONLY.search(value))

    named = [value for value in fields if refers(value)]
    physical = [value for value in fields if (PACKED.search(value) or PIECE_COUNT.search(value)
                                             or TOOLS_INCLUDED.search(value)
                                             or (refers(value) and DELIVERED.search(value)))]
    return any(first != second for first in named for second in physical)


class PackedArticleSearch(LegacyArticleSearch):
    def __init__(self, catalog, lexical):
        super().__init__(lexical, "legacy_article_confirmed")
        self.packaged = {
            leaf for leaf in catalog.leaves
            if sum(bool(PACK_REFERENCE.search(label) or TOOLS_INCLUDED.search(label))
                   for label in catalog.nodes[leaf].values()) >= 2
        }

    @lru_cache(maxsize=1024)
    def retrieve_product(self, product, limit):
        baseline = super().retrieve_product(product, limit)
        if (len(baseline) < limit or not supported_pack(product.evidence)
                or any(leaf in self.packaged for leaf, _ in baseline)):
            return baseline
        included = {leaf for leaf, _ in baseline}
        for leaf, score in super().retrieve_product(product, max(limit, 32)):
            if leaf in self.packaged and leaf not in included and score >= 0.60 * baseline[0][1]:
                return baseline[:-1] + [(leaf, min(baseline[-1][1], score))]
        return baseline
