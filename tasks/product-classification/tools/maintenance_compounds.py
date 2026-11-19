"""Disambiguate explicitly named maintenance compounds using delivery form."""

import re

from maintenance_search import ACCESSORY, DELIVERY_FIELDS, SPRAY, maintenance_index
from maintenance_title import NAME_FIELDS, TITLE_CONTEXT, title_key


CONSUMABLE_TYPES = (
    ("Kettingreiniger", re.compile(r"(?:fiets|aandrijf)?ketting[ -]*reiniger"),
     re.compile(r"\b(?:spuitbus|aerosol|fles|ontvetter|reinigingsmiddel)\w*\b")),
    ("Smeerspray", re.compile(r"(?:(?:hoogwaardige|professionele|algemene|industriële) )?smeerspray"), SPRAY),
    ("Spuitvet", re.compile(r"(?:(?:wit|witte) )?lithium[ -]*spuitvet|spuitvet op lithiumbasis"), SPRAY),
    ("Vet universeel", re.compile(r"(?:multifunctioneel|universeel) (?:smeer)?vet"),
     re.compile(r"\b(?:tube|pot|blik|smeervet)\w*\b")),
)
NEGATED_ITEM = re.compile(r"\b(?:geen|niet inbegrepen|alleen het hulpstuk)\b")
NON_SPRAY_DELIVERY = re.compile(r"\b(?:jerrycan|emmer|bulk|tube)\w*\b")


def compound_maintenance_candidate(catalog, product):
    titles, properties = set(), []
    for chunk in product.evidence.split(" | "):
        field, _, value = chunk.partition(": ")
        field = field.casefold()
        if field in NAME_FIELDS:
            titles.add(title_key(value))
        if field in DELIVERY_FIELDS or field in {"kind", "producttype"}:
            properties.append(title_key(value))
    if len(titles) != 1:
        return None
    title = titles.pop()
    if ACCESSORY.search(title) or NEGATED_ITEM.search(title):
        return None
    identity = TITLE_CONTEXT.split(title, maxsplit=1)[0]
    form = " ".join(value for value in properties if not NEGATED_ITEM.search(value))
    labels = maintenance_index(catalog)
    return next((labels[label] for label, name, support in CONSUMABLE_TYPES
                 if label in labels and name.fullmatch(identity) and support.search(form)
                 and (support is not SPRAY or not NON_SPRAY_DELIVERY.search(form))), None)
