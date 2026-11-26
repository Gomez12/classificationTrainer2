"""Recover a unique catalog department from explicitly named section and group fields."""

from collections import defaultdict

from tasks.ezbaseclassification.deliverables.agenttrained.runtime.assortment_fields import HIERARCHY_FIELDS
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.catalog_evidence import literal


class SectionGroupAssortment:
    """Fill the one missing hierarchy field only when the catalog determines it."""

    def __init__(self, catalog, assortment):
        self.assortment = assortment
        self.fields = {literal(field): (locale, level)
                       for locale, names in HIERARCHY_FIELDS.items() for level, field in enumerate(names)}
        departments = defaultdict(set)
        for leaf in catalog.leaves:
            for locale in catalog.languages:
                department, section, group, item = catalog.labels(leaf, locale)
                if all((department, section, group, item)):
                    departments[locale, literal(section), literal(group)].add((leaf.split("/", 1)[0], department))
        self.unique = {key: next(iter(value))[1] for key, value in departments.items() if len(value) == 1}

    def match(self, evidence):
        supplied = {}
        for chunk in evidence.split(" | "):
            field, delimiter, value = chunk.partition(": ")
            known = self.fields.get(literal(field))
            if known is None:
                continue
            locale, level = known
            value = literal(value)
            if level == 0 or not delimiter or not value:
                return None
            if supplied.setdefault((locale, level), value) != value:
                return None
        locales = {locale for locale, _ in supplied}
        if len(locales) != 1 or len(supplied) != 2:
            return None
        locale = next(iter(locales))
        department = self.unique.get((locale, supplied[locale, 1], supplied[locale, 2]))
        if department is None:
            return None
        field = HIERARCHY_FIELDS[locale][0]
        return self.assortment.match(f"{evidence} | {field}: {department}")
