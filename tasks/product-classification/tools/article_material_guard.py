"""Resolve an offered variant when the delivered article's material is corroborated."""

from functools import lru_cache
import re

from catalog_qualifier_guard import FIELDS, OTHER_MATERIALS, UNCERTAIN, dimension_values, incompatible
from product_names import DESCRIPTION_FIELDS, TITLE_FIELDS
from role_retrieval import words
from standard_evidence import TRAIT_PATTERNS


EXTRA_MATERIALS = {
    "carbon": re.compile(r"\b(?:carbon(?:e| fibre| fiber)?|koolstofvezel|kohlenstofffaser)\b"),
    "fiberglass": re.compile(r"\b(?:fibreglass|fiberglass|glasvezel|glasfaser|fibre de verre)\b"),
    "polycarbonate": re.compile(r"\b(?:polycarbonate?|polykarbonat)\b"),
    "polypropylene": re.compile(r"\b(?:polypropyleen|polypropylene|polypropylène|polypropylen)\b"),
}
MATERIAL_KEYS = {"material", "materiaal", "materiaux", "materiau", "matiere", "werkstoff", "werkstoffe"}
ROLE_IGNORE = {"type", "model", "fiche", "produit", "artikel", "product", "name"}


def materials(text):
    lowered = text.casefold()
    return dimension_values("material", lowered) | {
        name for name, expression in EXTRA_MATERIALS.items() if expression.search(lowered)
    }


def stem(token):
    return token.rstrip("sx") if len(token) >= 6 else token


def material_claim(evidence):
    fields = []
    for part in evidence.split(" | "):
        key, separator, value = part.partition(": ")
        if separator and value.strip():
            fields.append((key.casefold().strip(), value.strip()))
    names = {stem(token) for key, value in fields if key in TITLE_FIELDS
             for token in words(value) if token not in ROLE_IGNORE and len(token) >= 4}
    declared, prose = [], []
    for key, value in fields:
        key_words = set(words(key))
        scoped = key_words & MATERIAL_KEYS and {stem(token) for token in key_words - MATERIAL_KEYS} & names
        if (key in FIELDS["material"] or scoped) and len(value) <= 80:
            if UNCERTAIN.search(value.casefold()):
                return None
            declared.append(materials(value))
        elif key in DESCRIPTION_FIELDS or key.startswith(("specification", "specificatie")):
            prose.append(materials(value))
    if not declared or len(declared[0]) != 1 or any(value != declared[0] for value in declared):
        return None
    if declared[0] not in prose:
        return None
    value, = declared[0]
    return value


class ArticleMaterialGuard:
    def __init__(self, catalog):
        self.catalog = catalog

    @lru_cache(maxsize=4096)
    def variant(self, path):
        descriptions = tuple(self.catalog.nodes[path].get(tag, "") for tag in ("nl-NL", "en"))
        reported = [materials(label) for label in descriptions]
        if len(reported[0]) != 1 or reported[0] != reported[1]:
            return None
        value, = reported[0]
        pattern = EXTRA_MATERIALS.get(value) or TRAIT_PATTERNS.get(value) or re.compile(OTHER_MATERIALS[value])
        identity = tuple(tuple(words(pattern.sub("", label.casefold()))) for label in descriptions)
        return (value, identity) if all(identity) else None

    def compare(self, evidence, prediction, candidates):
        if prediction is None or (declared := material_claim(evidence)) is None:
            return {}, {}, None
        explicit = {"material": declared}
        variant = self.variant(prediction)
        if not variant or not incompatible("material", declared, variant[0]):
            return explicit, {}, None
        family = prediction.rsplit("/", 1)[0] + "/"
        available = [leaf for leaf in candidates if leaf.startswith(family)
                     and self.variant(leaf) == (declared, variant[1])]
        if len(available) != 1:
            return explicit, {}, None
        return explicit, {"material": (declared, variant[0])}, available[0]
