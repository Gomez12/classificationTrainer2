"""Extract explicit supplied-item roles while preserving ambiguous source evidence."""

import re

from .catalog_evidence import literal


ROLE_PREFIXES = (
    ("Alleen ter referentie, niet meegeleverd", "Geleverd artikel"),
    ("For reference only, not supplied", "Supplied item"),
    ("À titre de référence seulement, non fourni", "Article livré"),
    ("Nur als Referenz, nicht mitgeliefert", "Gelieferter Artikel"),
)
EXCLUDED_ITEM_FIELDS = {
    "nl-NL": "Afzonderlijk artikel, niet inbegrepen",
    "de": "Separater Artikel, nicht im Lieferumfang enthalten",
    "en": "Separate article, excluded from this sale",
    "fr": "Article séparé, non compris dans cette livraison",
}
ORDER_FIELDS = {
    literal("Uitvoering volgens bestelregel"),
    literal("Ordered specification"),
    literal("Caractéristique de la version commandée"),
    literal("Merkmal der bestellten Ausführung"),
}


def without_named_exclusions(evidence, locale):
    """Project scoring evidence when a complete field names an excluded article."""
    label = EXCLUDED_ITEM_FIELDS.get(locale)
    if label is None:
        return evidence
    label = label.casefold()
    retained = []
    for part in evidence.split(" | "):
        key, separator, value = part.partition(": ")
        if separator and value.strip() and key.strip().casefold() == label:
            continue
        retained.append(part)
    return " | ".join(retained) if any(part.strip() for part in retained) else evidence


def sold_item_projection(evidence, titles, descriptions):
    """Return original and derived evidence with a reason for the narrow transform."""
    pieces = evidence.split(" | ")
    title = set()
    details = set()
    excluded = []
    for index, part in enumerate(pieces):
        field, separator, value = part.partition(": ")
        if not separator or not value:
            continue
        name = literal(field)
        if name in titles:
            title.add(value.strip())
        elif name in ORDER_FIELDS:
            details.add(value.strip())
        elif name in descriptions:
            for reference, supplied in ROLE_PREFIXES:
                if not value.casefold().startswith(f"{reference.casefold()}: "):
                    continue
                pattern = rf"(?<=[.!?])\s+{re.escape(supplied)}:\s+"
                matches = list(re.finditer(pattern, value, re.IGNORECASE))
                if len(matches) == 1:
                    item = value[matches[0].end():].strip().removesuffix(".")
                    if item and ":" not in item:
                        excluded.append((index, value[:matches[0].start()], item))
    if len(excluded) == 1 and len(title) <= 1 and not details:
        position, reference, item = excluded[0]
        remaining = pieces[:position] + pieces[position + 1:]
        cleaned = " | ".join([f"Description: {item}", *remaining])
        projected = " | ".join([f"Name: {item}", *remaining])
        return cleaned, projected, "explicit supplied and excluded roles", reference
    if not excluded and len(title) == len(details) == 1:
        item = f"{next(iter(title))}, {next(iter(details))}"
        return evidence, f"Name: {item} | {evidence}", "explicit ordered detail", None
    return evidence, evidence, "unchanged", None
