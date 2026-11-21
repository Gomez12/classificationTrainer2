"""Probe catalog options corroborated by a sold type and distinct source properties."""

import re

from machine_article_fields import supported_power
from machine_function_search import MachineFunctionSearch, positive_function
from product_names import named_fields, normalized_name


EXPLICIT_VARIANT_MODE = "explicit_variant_front"
EXACT_LEAVES = {
    "parallel_pliers": "10838/14181/14264/12050",
    "fixed_drawer_cabinet": "9065/9868/9931/9933",
    "holed_torx_plus_bit": "10838/11035/11038/229179",
    "pneumatic_die_grinder": "17148/17744/17829/17833",
}
LOCKING_PLIERS = re.compile(r"\b(?:pince[- ](?:étau|etau)|griptang|locking plier|gripzange)\w*\b")
PARALLEL = re.compile(r"\b(?:parall[eè]l\w*|parallel\w*)\b")
DRAWER_CABINET = re.compile(r"\b(?:armoires? à tiroirs|ladekast\w*|drawer cabinets?|schubladenschrank)\b")
BIT = re.compile(r"\b(?:embouts?|bits?|schrauberbits?)\b")
TORX_PLUS = re.compile(r"\btorx\s*plus\b")
HOLE = re.compile(r"\b(?:avec trou|met gat|with hole|mit bohrung|ipr)\b")
DIE_GRINDER = re.compile(r"\b(?:ponceuse (?:à|de) (?:broches?|pointes?)|stiftslijp\w*|die grinder|stabschleifer)\b")
DEPENDENT_PART = re.compile(r"\b(?:accessoir\w*|spare parts?|onderdelen?|zubehör|"
                            r"pièces? de rechange|holders?|porte[- ]embout|jeu|sets?|satz)\b")
TOOL_CONFIGURATION = re.compile(r"\b(?:livr[ée]e? avec|geleverd met|supplied with|geliefert mit)\b")
AIR_CONNECTION = re.compile(r"\b(?:[1-9]\d*\s*/\s*[1-9]\d*|dn\s*[1-9]\d*)\b")
AIR_FLOW = re.compile(r"\b[1-9]\d*(?:[.,]\d+)?\s*(?:l|litres?)\s*/\s*(?:m|min|minute)\b")


def declared_fields(evidence):
    fields = {}
    for segment in evidence.split(" | "):
        field, separator, value = segment.partition(": ")
        if separator:
            fields.setdefault(normalized_name(field), set()).add(normalized_name(value))
    return fields


class ExplicitVariant:
    def __init__(self, catalog):
        if not set(EXACT_LEAVES.values()) <= set(catalog.leaves):
            raise ValueError("Explicit variant paths differ from the pinned EZ-base catalog")

    def choose(self, product):
        if product.reason:
            return None
        titles, descriptions = named_fields(product.evidence)
        if len(titles) != 1 or not descriptions:
            return None
        title, = titles
        named = titles | descriptions
        if any(DEPENDENT_PART.search(value) for value in named):
            return None
        fields = declared_fields(product.evidence)
        specifications = fields.get("specification 1", set())
        kinds = fields.get("kind", set())
        if any(LOCKING_PLIERS.search(value) for value in named) and PARALLEL.search(title):
            if any(positive_function(PARALLEL, value) for value in kinds | specifications):
                return EXACT_LEAVES["parallel_pliers"]
        if DRAWER_CABINET.search(title) and all(DRAWER_CABINET.search(value) for value in descriptions):
            mobile = fields.get("roulant", set()) | fields.get("verrijdbaar", set()) | fields.get("mobile", set())
            materials = fields.get("matériau", set()) | fields.get("materiaal", set()) | fields.get("material", set())
            if mobile and mobile <= {"non", "nee", "no"} and materials and materials <= {"acier", "staal", "steel"}:
                return EXACT_LEAVES["fixed_drawer_cabinet"]
        if all(BIT.search(value) and TORX_PLUS.search(value) for value in named) and positive_function(HOLE, title):
            technical = fields.get("calibre de pointe", set()) | kinds | specifications
            if any(positive_function(HOLE, value) for value in technical):
                return EXACT_LEAVES["holed_torx_plus_bit"]
        if all(DIE_GRINDER.search(value) for value in named):
            connection = fields.get("raccordement d'air", set()) | fields.get("air connection", set())
            consumption = fields.get("débit d'air", set()) | fields.get("air consumption", set())
            conflicting = supported_power(list(titles), list(descriptions), list(specifications)) - {"air"}
            if (not conflicting and any(AIR_CONNECTION.search(value) for value in connection)
                    and any(AIR_FLOW.search(value) for value in consumption)
                    and not any(DEPENDENT_PART.search(TOOL_CONFIGURATION.split(value, maxsplit=1)[0])
                                for value in specifications)):
                return EXACT_LEAVES["pneumatic_die_grinder"]
        return None


class ExplicitVariantSearch(MachineFunctionSearch):
    def __init__(self, catalog, lexical):
        super().__init__(catalog, lexical)
        self.variants = ExplicitVariant(catalog)

    def retrieve_product(self, product, limit):
        ranked = super().retrieve_product(product, limit)
        if limit < 4 or len(ranked) != limit or self.query(product) or self.supported_leaf(product):
            return ranked
        leaf = self.variants.choose(product)
        if not leaf or ranked[0][0] == leaf:
            return ranked
        return ([(leaf, ranked[0][1])] + [row for row in ranked if row[0] != leaf])[:limit]
