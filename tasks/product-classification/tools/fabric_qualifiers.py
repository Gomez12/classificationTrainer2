"""Normalize explicit fiber descriptions that include sourcing qualifiers."""

from dataclasses import replace
import re

from catalog_textile import exact_garment_name
from textile_search import FIBERS, FIELDS
from workwear_names import workwear_name_candidate


FIBER_NAMES = "|".join(re.escape(name) for name in sorted(FIBERS, key=lambda name: (-len(name), name)))
LEADING = re.compile(
    rf"\b(?:biologisch|biologische|organic|gerecycled|gerecyclede|recycled|recycelt(?:e[nmrs]?)?)"
    rf"[ -]+({FIBER_NAMES})\b", re.IGNORECASE,
)
TRAILING = re.compile(rf"\b({FIBER_NAMES})\s+(?:recyclé|recyclée|biologique)\b", re.IGNORECASE)


def qualified_fabric_candidate(catalog, product):
    updated = []
    for chunk in product.evidence.split(" | "):
        key, separator, value = chunk.partition(": ")
        if separator and key.casefold() in FIELDS:
            value = TRAILING.sub(r"\1", LEADING.sub(r"\1", value))
        updated.append(f"{key}{separator}{value}")
    evidence = " | ".join(updated)
    if evidence == product.evidence:
        return None
    normalized = replace(product, evidence=evidence)
    return (workwear_name_candidate(catalog, normalized) or
            exact_garment_name(catalog, normalized, None))
