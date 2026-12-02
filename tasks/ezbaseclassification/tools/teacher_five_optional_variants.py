"""Separate explicitly offered alternatives from the identified sold version."""

import re

from tasks.ezbaseclassification.deliverables.agenttrained.runtime.catalog_evidence import literal
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.supplied_fields import ORDER_FIELDS


MARKERS = {
    "en": ("but is also available with", "it is also available with", "also available with"),
    "nl": ("maar is ook verkrijgbaar met", "deze is ook verkrijgbaar met", "ook verkrijgbaar met", "ook leverbaar met"),
    "de": ("ist aber auch erhältlich mit", "ist auch erhältlich mit", "auch erhältlich mit"),
    "fr": ("mais est également disponible avec", "il est aussi disponible avec", "également disponible avec",
           "aussi disponible avec"),
}
PATTERNS = {
    language: re.compile(
        r"(?<!\w)(?:" + "|".join(map(re.escape, phrases)) + r")\s+\S.*?(?P<terminator>[.!?](?=\s|$)|$)",
        re.IGNORECASE,
    )
    for language, phrases in MARKERS.items()
}
AUTHORITY = ORDER_FIELDS | {"motor", "moteur"}


def project(evidence, locale):
    pattern = PATTERNS.get(locale.lower().split("-", 1)[0])
    if pattern is None:
        return evidence
    pieces = evidence.split(" | ")
    details = {}
    candidates = []
    for position, piece in enumerate(pieces):
        key, sep, value = piece.partition(": ")
        if not sep or not value.strip():
            continue
        label = literal(key)
        if label in AUTHORITY:
            details.setdefault(label, set()).add(literal(value))
        if label in {"description", "omschrijving", "beschreibung"} or label.startswith("specification"):
            candidates.extend((position, key, value, match) for match in pattern.finditer(value))
    if not details or any(len(values) != 1 for values in details.values()) or len(candidates) != 1:
        return evidence
    position, key, value, match = candidates[0]
    left = value[:match.start()].rstrip(" ,")
    right = value[match.end():].lstrip()
    if left and left[-1] not in ".!?" and match["terminator"]:
        left += match["terminator"]
    replacement = " ".join(part for part in (left, right) if part)
    if replacement:
        pieces[position] = f"{key}: {replacement}"
    else:
        pieces.pop(position)
    return " | ".join(pieces)
