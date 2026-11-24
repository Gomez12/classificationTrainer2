"""Extract narrow, explicit supplied-item and reference-only roles from product fields."""

import re

from breadth_datasets import WORDS, folding


SUPPLY_FIELDS = {folding(values[0]) for values in WORDS.values()} | {
    "ordered item", "besteld artikel", "article commandé", "bestellter artikel",
}
DESCRIPTION_FIELDS = {
    "description", "omschrijving", "beschreibung", "description1", "omschrijvingartikel", "description article",
}
REFERENCE_PREFIXES = tuple(folding(values[-1]) for values in WORDS.values()) + (
    "niet meegeleverd", "wordt niet meegeleverd", "not supplied", "not included", "non fourni",
    "non inclus", "nicht im lieferumfang", "nicht mitgeliefert",
)
SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[A-ZÀ-ÖØ-Þ])")


def is_reference_only(value):
    normalized = folding(value)
    return any(normalized == marker or normalized.startswith(marker + " ") for marker in REFERENCE_PREFIXES)


def evidence_without_reference(evidence):
    parts = evidence.split(" | ")
    fields = [(part, *part.partition(": ")) for part in parts]
    supplied = {folding(value) for _, key, separator, value in fields
                if separator and folding(key) in SUPPLY_FIELDS and len(folding(value)) > 2
                and not is_reference_only(value)}
    if len(supplied) != 1:
        return evidence
    selected = []
    for part, key, separator, value in fields:
        if separator and folding(key) in DESCRIPTION_FIELDS and is_reference_only(value):
            notes = SENTENCE_BOUNDARY.split(value, maxsplit=1)
            if len(notes) == 2:
                selected.append(f"{key}: {notes[1]}")
        else:
            selected.append(part)
    return " | ".join(selected)
