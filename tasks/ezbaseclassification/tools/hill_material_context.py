"""Scope explicit material evidence to the supplied catalogue variant."""

from collections import defaultdict

from hill_physical_variant_panels import FORMAT, GRADE_ALIASES, suffix_patterns
from hill_reviewed_material_panels import independent_materials
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.catalog_evidence import literal


PATTERNS = {locale: pattern for locale, axis, pattern in suffix_patterns() if axis == "material"}


def material_value(value, locale):
    canonical = literal(value)
    return literal(GRADE_ALIASES.get(canonical, value)) if locale == "de" else canonical


def fields(evidence, locale):
    title, material, _, description, separate = FORMAT[locale]
    records = defaultdict(list)
    chunks = evidence.split(" | ")
    for position, chunk in enumerate(chunks):
        key, separator, value = chunk.partition(": ")
        if separator and value:
            records[literal(key)].append((position, value))
    return chunks, records[literal(title)], records[literal(material)], records[literal(description)], separate


def material_choices(menu, catalog, locale, title):
    grouped = defaultdict(lambda: defaultdict(set))
    for path in menu:
        caption = catalog.labels(path, locale)[-1]
        if not caption:
            continue
        match = PATTERNS[locale].search(caption)
        if match and literal(caption[:match.start()].rstrip(", ")) == literal(title):
            family = path.rpartition("/")[0]
            grouped[family][material_value(match[1], locale)].add(literal(caption))
    return grouped


def project_separate_variant(evidence, menu, catalog, locale):
    if locale not in FORMAT:
        return evidence
    chunks, names, materials, details, marker = fields(evidence, locale)
    if len(names) != 1 or len(materials) != 1:
        return evidence
    grouped = material_choices(menu, catalog, locale, names[0][1])
    supplied = material_value(materials[0][1], locale)
    marker = literal(marker) + ": "
    removable = set()
    for position, value in details:
        text = literal(value)
        if not text.startswith(marker):
            continue
        alternate = text.removeprefix(marker).removesuffix(".")
        if any(supplied in choices and any(alternate in captions for material, captions in choices.items()
                                             if independent_materials(supplied, material)) for choices in grouped.values()):
            removable.add(position)
    return " | ".join(text for index, text in enumerate(chunks) if index not in removable) if len(removable) == 1 else evidence


def incompatible_supplied_materials(evidence, menu, catalog, locale):
    if locale not in FORMAT:
        return False
    _, names, values, _, _ = fields(evidence, locale)
    if len(names) != 1:
        return False
    materials = {material_value(text, locale) for _, text in values}
    if len(materials) != 2 or not independent_materials(*materials):
        return False
    grouped = material_choices(menu, catalog, locale, names[0][1])
    return any(materials <= choices.keys() for choices in grouped.values())
