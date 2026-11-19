"""Resolve explicit maintenance article names before reading incidental products."""

from collections import defaultdict
from functools import lru_cache
import re

from maintenance_search import ACCESSORY, DELIVERY_FIELDS, maintenance_index, specific_labels


NAME_FIELDS = {"name", "naam", "article name", "articlename", "productname", "productnaam"}
TITLE_CONTEXT = re.compile(r"\s*(?:[,;]|\b(?:voor|for|für|pour)\b)\s*", re.IGNORECASE)
SPECIFICATION_SUFFIX = re.compile(r"\s+(?:dot|din|en|iso|sae)\s*\d[\d./:-]*[a-z]?$", re.IGNORECASE)


def title_key(value):
    return " ".join(value.casefold().split())


@lru_cache(maxsize=4)
def exact_title_index(catalog):
    matches = defaultdict(set)
    for leaf in catalog.leaves:
        for name in set(catalog.nodes[leaf].values()):
            if name and sum(character.isalpha() for character in name) >= 10:
                matches[title_key(name)].add(leaf)
    return {name: path for name, paths in matches.items() if len(paths) == 1
            for path in paths if path.startswith("6952/")}


def title_maintenance_candidate(catalog, product, *, specification_suffix=False):
    names, delivery = set(), []
    for chunk in product.evidence.split(" | "):
        field, _, value = chunk.partition(": ")
        field = field.casefold()
        if field in NAME_FIELDS:
            names.add(title_key(value))
        if field in DELIVERY_FIELDS:
            delivery.append(value)
    if len(names) != 1:
        return None
    name = names.pop()
    if ACCESSORY.search(name):
        return None
    primary_name = TITLE_CONTEXT.split(name, maxsplit=1)[0]
    index = exact_title_index(catalog)
    if leaf := index.get(primary_name):
        return leaf
    if specification_suffix and (leaf := index.get(SPECIFICATION_SUFFIX.sub("", primary_name))):
        return leaf
    labels = specific_labels(primary_name, " ".join(delivery))
    if len(labels) == 1:
        return maintenance_index(catalog).get(labels.pop())
    return None
