"""Extract explicit supplied-item roles while preserving ambiguous source evidence."""

import re

from .catalog_evidence import literal


ROLE_PREFIXES = (
    ("Alleen ter referentie, niet meegeleverd", "Geleverd artikel"),
    ("For reference only, not supplied", "Supplied item"),
    ("À titre de référence seulement, non fourni", "Article livré"),
    ("Nur als Referenz, nicht mitgeliefert", "Gelieferter Artikel"),
)
ORDER_FIELDS = {
    literal("Uitvoering volgens bestelregel"),
    literal("Ordered specification"),
    literal("Caractéristique de la version commandée"),
    literal("Merkmal der bestellten Ausführung"),
}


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
