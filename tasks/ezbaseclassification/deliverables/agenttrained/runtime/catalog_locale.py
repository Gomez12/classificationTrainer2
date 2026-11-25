"""Infer the catalog-choice locale from an explicitly typed, valid assortment."""

from .assortment_fields import HIERARCHY_FIELDS
from .catalog_evidence import literal


class CatalogChoiceLocale:
    def __init__(self, catalog):
        self.fields = {literal(field): (locale, level)
                       for locale, names in HIERARCHY_FIELDS.items() for level, field in enumerate(names)}
        self.parents = set()
        for family in catalog.nodes:
            if family.count("/") != 2:
                continue
            pieces = family.split("/")
            nodes = [catalog.nodes["/".join(pieces[:level])] for level in range(1, 4)]
            for locale in catalog.languages:
                if all(locale in values for values in nodes):
                    self.parents.add((locale, tuple(literal(values[locale]) for values in nodes)))

    def match(self, evidence):
        values = [set() for _ in range(3)]
        locales = set()
        for item in evidence.split(" | "):
            key, sep, content = item.partition(": ")
            field = self.fields.get(literal(key))
            if field and sep and content.strip():
                locale, level = field
                values[level].add(literal(content))
                locales.add(locale)
        if len(locales) != 1 or any(len(fields) != 1 for fields in values):
            return None
        locale = next(iter(locales))
        signed = (locale, tuple(next(iter(fields)) for fields in values))
        return locale if signed in self.parents else None
