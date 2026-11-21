"""Probe catalog options corroborated by a sold type and distinct source properties."""

import re

from machine_function_search import MachineFunctionSearch, positive_function
from product_names import named_fields, normalized_name


EXPLICIT_VARIANT_MODE = "explicit_variant_front"
EXACT_LEAVES = {
    "parallel_pliers": "10838/14181/14264/12050",
    "holed_torx_plus_bit": "10838/11035/11038/229179",
}
LOCKING_PLIERS = re.compile(r"\b(?:pince[- ](?:étau|etau)|(?:parallel)?griptang|locking plier|gripzange)\w*\b")
PARALLEL = re.compile(r"\b(?:parall[eè]l\w*|parallel\w*)\b")
BIT = re.compile(r"\b(?:embouts?|bits?|schrauberbits?)\b")
TORX_PLUS = re.compile(r"\btorx\s*plus\b")
HOLE = re.compile(r"\b(?:avec trou|met gat|with hole|mit (?:bohrung|loch)|ipr)\b")
DEPENDENT_PART = re.compile(r"\b(?:accessoir\w*|spare parts?|replacement jaw|replaceable jaw|jaw only|"
                            r"onderdelen?|vervangbek\w*|alleen (?:de )?bek|zubehör|ersatzbacke\w*|"
                            r"pièces? de rechange|mors seul|mors de rechange|holders?|"
                            r"porte[- ]embout|jeu|sets?|satz)\b")
UNCERTAIN = re.compile(r"\b(?:en option|optional|optioneel|wahlweise|ou le mors|or the jaw|"
                       r"alternate[s]? between|alterne entre|sold separately|vendu\w* séparément)\b")
NONPARALLEL = re.compile(r"\b(?:non[- ]parall[eè]l\w*|not parallel|niet parallel|nicht parallel|"
                         r"curved jaws|mors courbes|gebogen bekken)\b")
SOLID_TIP = re.compile(r"\b(?:solid tip|unpierced|non[- ]perc[ée]\w*|sans (?:trou|perçage)|zonder (?:gat|boring)|"
                        r"massieve punt|ohne (?:loch|bohrung)|pointe pleine|"
                        r"six[- ]lobe\w*|six lobes|zes lobben|sechs lappen)\b")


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

    @staticmethod
    def might_apply(evidence):
        text = evidence.casefold()
        return bool(TORX_PLUS.search(text) or (LOCKING_PLIERS.search(text) and PARALLEL.search(text)))

    def choose(self, product):
        if product.reason:
            return None
        titles, descriptions = named_fields(product.evidence)
        if len(titles) != 1 or not descriptions:
            return None
        title, = titles
        named = titles | descriptions
        fields = declared_fields(product.evidence)
        specifications = fields.get("specification 1", set())
        kinds = fields.get("kind", set())
        delivery = fields.get("contenu", set()) | fields.get("package content", set())
        independent = kinds | specifications | delivery
        if any(DEPENDENT_PART.search(value) or UNCERTAIN.search(value) for value in named | independent):
            return None
        if any(LOCKING_PLIERS.search(value) for value in named) and positive_function(PARALLEL, title):
            if (not any(NONPARALLEL.search(value) for value in named | independent)
                    and any(positive_function(PARALLEL, value) for value in kinds | specifications)):
                return EXACT_LEAVES["parallel_pliers"]
        if BIT.search(title) and TORX_PLUS.search(title) and positive_function(HOLE, title):
            technical = fields.get("calibre de pointe", set()) | kinds | specifications
            if (not any(SOLID_TIP.search(value) for value in named | technical)
                    and any(positive_function(HOLE, value) for value in technical)
                    and any(TORX_PLUS.search(value) for value in descriptions | technical)):
                return EXACT_LEAVES["holed_torx_plus_bit"]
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
