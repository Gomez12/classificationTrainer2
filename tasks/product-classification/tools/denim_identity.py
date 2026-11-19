"""Recognize qualified denim trousers in sparse supplier titles."""

from functools import lru_cache
import re

from catalog_textile import NAME_FIELDS
from maintenance_title import title_key
from textile_search import FIELDS


DENIM = re.compile(r"\b(?:denim|jeansstof|spijkerstof)\b")
JEANS = re.compile(r"\b(?:(?:werk)?jeans(?:broek)?|spijkerbroek\w*|denimbroek\w*|denim (?:trousers|pants))\b")
TROUSERS = re.compile(r"\b(?:\w*broek\w*|trousers|pants|pantalon\w*|\w*hose\w*)\b")
OTHER_PRODUCT = re.compile(
    r"\b(?:shorts?|bermuda\w*|korte broek|\w*jack\w*|jas\w*|vest\w*|"
    r"riem\w*|belt\w*|buckle\w*|gesp\w*|patch\w*|tas\w*|pouch\w*|repair kit)\b"
)
MIXED_FABRIC = re.compile(
    r"\b(?:elast(?:an[e]?|aan)|polyester|polyamid\w*|nylon|viscos\w*|lyocell|elasthan|élasthanne|spandex)\b"
    r"|\d+(?:[.,]\d+)?\s*%\s*(?:stretch|t400)\b"
)
PURE_COTTON = re.compile(r"\b100\s*%\s*(?:cotton|katoen|baumwolle|coton)\b")
NEGATED_DENIM = re.compile(r"\b(?:geen|zonder|not|without)\s+(?:echte?\s+|real\s+)?denim\b")
WAIST = {"breedtemaat", "taillemaat", "waist", "waist size", "bundweite"}
INSEAM = {"lengtemaat", "binnenbeenlengte", "inseam", "inside leg", "schrittlänge"}
DESCRIPTIONS = {"description", "omschrijving", "beschreibung", "productdescription"}
SPECIFICATIONS = {"specificationheader", "specificatie", "specifications", "technical specification"}
USE_CONTEXT = re.compile(r"\b(?:voor|for|für|pour)\b")


@lru_cache(maxsize=4)
def denim_leaf(catalog):
    leaves = [path for path in catalog.leaves
              if catalog.nodes[path].get("nl-NL", "").casefold() == "spijkerbroek, jeansstof"]
    return leaves[0] if len(leaves) == 1 else None


def denim_trouser_candidate(catalog, product):
    descriptive, technical, materials, dimensions = [], [], [], set()
    for chunk in product.evidence.split(" | "):
        field, separator, value = chunk.partition(": ")
        if not separator:
            continue
        field, value = title_key(field), title_key(value)
        if field in NAME_FIELDS or field in DESCRIPTIONS:
            descriptive.append(USE_CONTEXT.split(value, maxsplit=1)[0])
        elif field in SPECIFICATIONS or field.startswith("specification "):
            technical.append(value)
        elif field in FIELDS:
            materials.append(value)
        elif field in WAIST | INSEAM and re.search(r"\d", value):
            dimensions.add(field)
    primary, support, fabric = " ".join(descriptive), " ".join(technical), " ".join(materials)
    if (not MIXED_FABRIC.search(fabric) or PURE_COTTON.search(fabric)
            or OTHER_PRODUCT.search(primary) or NEGATED_DENIM.search(f"{primary} {fabric}")):
        return None
    has_sizes = bool(WAIST & dimensions and INSEAM & dimensions)
    sized_trousers = has_sizes and TROUSERS.search(f"{primary} {support}")
    if DENIM.search(f"{primary} {fabric}") and (JEANS.search(primary) or sized_trousers):
        return denim_leaf(catalog)
    if sized_trousers and DENIM.search(support) and not NEGATED_DENIM.search(support):
        return denim_leaf(catalog)
    return None
