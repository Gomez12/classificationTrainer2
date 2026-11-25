"""Identify a nonunique catalog caption when the article supplies no other evidence."""

from .catalog_evidence import literal


def ambiguous_literal(evidence, paths, title_fields, description_fields, order_fields, localized_titles):
    if len(paths) < 2:
        return False
    seen = False
    for section in evidence.split(" | "):
        field, separator, raw = section.partition(": ")
        if not separator or not raw:
            return False
        key = literal(field)
        if key in description_fields:
            field, separator, raw = raw.partition(": ")
            if not separator or not raw:
                return False
            key = literal(field)
        if key not in title_fields and key not in order_fields and key not in localized_titles:
            return False
        seen = True
    return seen
