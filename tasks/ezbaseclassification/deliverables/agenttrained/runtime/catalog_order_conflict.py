"""Detect mutually incompatible choices in explicitly supplied order fields."""

from .catalog_evidence import literal


def incompatible_ordered_variants(evidence, agreement):
    alternatives = {}
    for chunk in evidence.split(" | "):
        field, separator, value = chunk.partition(": ")
        if not separator:
            continue
        name = literal(field)
        if name in agreement.descriptions:
            field, separator, value = value.partition(": ")
            name = literal(field)
        if separator and name in agreement.order_fields:
            caption = literal(value)
            if matches := agreement.items.get(caption):
                alternatives[caption] = matches
    return len(alternatives) > 1 and not set.intersection(*(set(paths) for paths in alternatives.values()))
