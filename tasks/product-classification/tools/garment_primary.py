"""Resolve exact workwear type names with no more specific sibling label."""

from collections import defaultdict
from functools import lru_cache
import re
from unicodedata import normalize

from catalog_textile import NAME_FIELDS, applicable_family


WORKWEAR = "7819/7830/"
PROTECTIVE_FAMILY = re.compile(r"\b(?:las|esd|chemie|antistatisch|hitte|koude)\w*", re.IGNORECASE)
VARIANT_SEPARATOR = re.compile(r"[,.]")


def name_key(value):
    return " ".join(normalize("NFKC", value).casefold().split())


@lru_cache(maxsize=4)
def unique_garment_types(catalog):
    names = defaultdict(set)
    variant_heads = set()
    for path in catalog.leaves:
        descriptions = catalog.nodes[path]
        for value in descriptions.values():
            if value:
                names[name_key(value)].add(path)
        if path.startswith(WORKWEAR):
            dutch = name_key(descriptions.get("nl-NL", ""))
            pieces = VARIANT_SEPARATOR.split(dutch, maxsplit=1)
            if len(pieces) == 2:
                variant_heads.add(pieces[0].strip())

    result = {}
    for name, paths in names.items():
        if len(paths) != 1:
            continue
        path = next(iter(paths))
        if not path.startswith(WORKWEAR):
            continue
        dutch = name_key(catalog.nodes[path].get("nl-NL", ""))
        parent = path.rsplit("/", 1)[0]
        if (dutch and dutch not in variant_heads and not VARIANT_SEPARATOR.search(dutch)
                and not PROTECTIVE_FAMILY.search(catalog.nodes[parent].get("nl-NL", ""))):
            result[name] = path
    return result


def primary_garment_candidate(catalog, product):
    names = {name_key(value) for field, separator, value in
             (chunk.partition(": ") for chunk in product.evidence.split(" | "))
             if separator and field.casefold() in NAME_FIELDS}
    if len(names) != 1:
        return None
    if (leaf := unique_garment_types(catalog).get(names.pop())) and applicable_family(catalog, leaf, product.evidence):
        return leaf
    return None
