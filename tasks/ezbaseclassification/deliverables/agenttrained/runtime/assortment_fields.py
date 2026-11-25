"""Resolve explicit supplied items against independent assortment fields."""

from .catalog_evidence import CaptionAgreement, literal
from .supplied_fields import ROLE_PREFIXES, sold_item_projection


HIERARCHY_FIELDS = {
    "nl-NL": ("Afdeling", "Rubriek", "Artikelgroep"),
    "en": ("Department", "Section", "Product group"),
    "fr": ("Département", "Rubrique", "Groupe de produits"),
    "de": ("Abteilung", "Rubrik", "Artikelgruppe"),
}


class AssortmentFields:
    """Require consistent occupied fields for every catalog level."""

    def __init__(self, catalog, title_fields, description_fields):
        self.agreement = CaptionAgreement(catalog, title_fields, description_fields)
        self.names = self.agreement.names
        self.descriptions = self.agreement.descriptions
        self.levels = {literal(field): (level, locale) for locale, fields in HIERARCHY_FIELDS.items()
                       for level, field in enumerate(fields)}
        self.reference_starters = tuple(literal(prefix) for prefix, _ in ROLE_PREFIXES)

    def match(self, evidence):
        paths = [set() for _ in range(3)]
        names, translations = set(), []
        observed_locales = set()
        unresolved_reference = False
        for chunk in evidence.split(" | "):
            field, separator, raw = chunk.partition(": ")
            if not separator or not raw.strip():
                continue
            key = literal(field)
            if key in self.levels:
                level, locale = self.levels[key]
                paths[level].add(raw.strip())
                observed_locales.add(locale)
            elif key in self.names:
                names.add(raw.strip())
            elif key in self.agreement.signature_fields:
                translations.append(chunk)
            elif key in self.descriptions and literal(raw).startswith(self.reference_starters):
                unresolved_reference = True
        if len(names) != 1 or len(observed_locales) != 1 or any(len(level) != 1 for level in paths):
            return None
        _, projected, role, _ = sold_item_projection(evidence, self.names, self.descriptions)
        if role == "explicit supplied and excluded roles":
            item = projected.split(" | ", 1)[0].removeprefix("Name: ")
            parent_title = literal(next(iter(paths[2])))
            original = literal(next(iter(names)))
            if original not in (parent_title, literal(item)):
                return None
        elif unresolved_reference:
            return None
        elif role == "explicit ordered detail":
            item = projected.split(" | ", 1)[0].removeprefix("Name: ")
        else:
            item = next(iter(names))
        assortment = " / ".join(next(iter(level)) for level in paths)
        locale = next(iter(observed_locales))
        localized = f"Supplier specification ({locale}): {assortment} / {item}"
        parts = [f"Name: {item}", f"Assortment: {assortment}", localized, *translations]
        return self.agreement.inspect(" | ".join(parts)).corroborated
