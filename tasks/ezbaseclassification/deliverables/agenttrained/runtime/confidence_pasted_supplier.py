"""Recover the product name and descriptive fields from pasted supplier metadata."""

import re

from .catalog_evidence import FIELDS
from .confidence_context import SUPPLIED_FIELDS
from .confidence_inline import split_fields


IDENTITY_FIELDS = {"brand", "merk", "marque", "marke", "type", "kind", "model"}
OTHER_FIELDS = (
    "SpecificationHeader", r"Specification [0-9]+", r"Product property [A-Za-z]+",
    "Material", "Materiaal", "Matière", "Kleur", "Colour", "Size", "Weight", "Length",
    "Breedte", "Hoogte", "Diepte", "Toepassing", "Oppervlaktebescherming",
)
METADATA_MARKER = re.compile(
    rf"(?<!\S)(?P<field>{'|'.join([*sorted(IDENTITY_FIELDS), *OTHER_FIELDS])}):\s+", re.I
)
CATALOG_FIELDS = SUPPLIED_FIELDS | {field for fields in FIELDS.values() for field in fields[:2]}
CATALOG_MARKER = re.compile(rf"(?<!\S)(?:{'|'.join(map(re.escape, sorted(CATALOG_FIELDS)))}):\s+", re.I)


def confidence_evidence(evidence, terms):
    """Use the recovered fields only for confidence features."""
    key, separator, description = evidence.partition(": ")
    if not separator or key.casefold() != "description" or " | " in evidence or CATALOG_MARKER.search(description):
        return evidence
    lead, fields = split_fields(description, METADATA_MARKER)
    if not fields.keys() & (IDENTITY_FIELDS | {"specificationheader"}) or not terms(lead):
        return evidence
    chunks = [f"Name: {lead.strip()}"]
    for key, values in fields.items():
        if key.startswith("specification"):
            chunks.extend(f"Description: {value}" for value in values)
        elif key not in IDENTITY_FIELDS:
            chunks.extend(f"{key}: {value}" for value in values)
    return " | ".join(chunks)
