"""Resolve general footwear grades whose official labels use Unicode spaces."""

from functools import lru_cache

from footwear_search import (
    GENERIC_NAMES, GEOMETRY, GRADE, NEGATED_GRADE, NON_PRODUCT, QUALIFYING_FIELDS,
    SAFETY_FOOTWEAR, SPECIALIZED_FOOTWEAR,
)
from footwear_aliases import ALIASES, DESCRIPTIVE_FIELDS


@lru_cache(maxsize=4)
def unicode_grade_index(catalog):
    matches = {}
    for leaf in catalog.leaves:
        parent = leaf.rsplit("/", 1)[0]
        if parent not in GEOMETRY:
            continue
        name = catalog.nodes[leaf].get("nl-NL", "")
        normalized = " ".join(name.split())
        kind, _, grade = normalized.rpartition(" ")
        if kind.casefold() == GENERIC_NAMES[parent] and GRADE.fullmatch(grade):
            matches.setdefault((parent, grade.upper()), []).append((leaf, name != normalized))
    return {key: options[0][0] for key, options in matches.items()
            if len(options) == 1 and options[0][1]}


def unicode_footwear_candidate(catalog, product):
    original, rewritten = [], []
    for chunk in product.evidence.split(" | "):
        field, _, value = chunk.partition(": ")
        field = field.casefold()
        if field not in QUALIFYING_FIELDS:
            continue
        value = " ".join(value.split())
        original.append(value)
        if field in DESCRIPTIVE_FIELDS:
            for expression, replacement in ALIASES:
                value = expression.sub(replacement, value)
        rewritten.append(value)
    evidence = " ".join(original)
    if (not SAFETY_FOOTWEAR.search(evidence) or NON_PRODUCT.search(evidence)
            or NEGATED_GRADE.search(evidence) or SPECIALIZED_FOOTWEAR.search(evidence)):
        return None
    grades = {grade.upper() for grade in GRADE.findall(evidence)}
    families = [family for family, pattern in GEOMETRY.items()
                if pattern.search(" ".join(rewritten))]
    if len(grades) != 1 or len(families) != 1:
        return None
    return unicode_grade_index(catalog).get((families[0], grades.pop()))
