"""Freeze material contrasts only when the named materials are independently distinguishable."""

from itertools import combinations
from unittest.mock import patch

import hill_physical_variant_panels as physical
from hill_physical_variant_panels import article, family, inventory
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.catalog_evidence import literal


POLYAMIDES = {"nylon", "polyamide", "polyamid"}
PLASTIC = {"kunststof", "kunststoff", "plastic", "plastique"}
POLYMERS = PLASTIC | POLYAMIDES | {"rubber", "gummi", "caoutchouc", "polypropyleen", "polypropylen",
                                  "polypropylene", "polypropylène", "pvc"}
STEELS = {"staal", "stahl", "steel", "acier", "rvs", "edelstahl", "stainless steel", "acier inoxydable"}
STEEL_GRADES = {"a1", "v2a", "v4a"} | {f"{base} {grade}" for base in STEELS for grade in ("a1", "a2", "a4")}


def independent_materials(left, right):
    values = {literal(left), literal(right)}
    if len(values) != 2 or values <= POLYAMIDES:
        return False
    if values & PLASTIC and values <= POLYMERS:
        return False
    if values & STEELS and values <= STEELS | STEEL_GRADES:
        return False
    return True


def validated_pairs(catalog):
    result = {}
    for family, entries in inventory(catalog).items():
        allowed = [(locale, axis, pair) for locale, axis, choices in entries if axis == "material"
                   for pair in combinations(choices, 2) if independent_materials(pair[0][2], pair[1][2])]
        if allowed:
            result[family] = allowed
    return result


def distinct_options(split, index, shape, catalog, by_section, all_paths, rng, mode, position):
    parent, locale, _, choices = shape
    names = {literal(catalog.labels(path, locale)[-1]) for path, _, _ in choices}

    def distinct(path):
        return family(path) != parent and literal(catalog.labels(path, locale)[-1]) not in names

    section = family(parent)
    other_options = [path for path in by_section[section] if distinct(path)]
    fallback = all_paths if len(other_options) >= 6 else [path for path in all_paths if distinct(path)]
    return article(split, index, shape, catalog, {section: other_options}, fallback, rng, mode, position)


if __name__ == "__main__":
    with patch.multiple(physical, inventory=validated_pairs, article=distinct_options):
        physical.main()
