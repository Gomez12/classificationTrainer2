"""Map supplier garment names to catalog concepts supported by exact fabric evidence."""

from dataclasses import replace
import re

from catalog_textile import NAME_FIELDS, exact_garment_name
from maintenance_title import title_key


ALIASES = {
    "poloshirt": "polo",
    "polo shirt": "polo",
    "thermojas": "thermojack",
    "thermo jas": "thermojack",
    "softshell jas": "softshelljack",
    "softshell-jack": "softshelljack",
}
WORK_POCKETS = re.compile(r"broek met (?:knie|dijbeen)zakken")
WORK_TROUSERS = re.compile(r"\bwerkbroe(?:k|ken)\b")
CONTRAST_COLOR = re.compile(r"\b(?:fluorescerende contrastkleur|fluorescent contrast (?:color|colour))\b")
MAIN_VISIBILITY = re.compile(r"\b(?:20471|reflectie(?:s|band\w*)?)\b|\bfluorescerend[,.;]")
NEGATED_VISIBILITY = re.compile(
    r"\b(?:zonder|geen|niet|without|no)\s+(?:gecertificeerde?\s+)?"
    r"(?:reflectie\w*|signaalkleding|hi[- ]vis\w*|fluorescerend\w*)\b"
)


def workwear_name_candidate(catalog, product):
    fields = [chunk.partition(": ") for chunk in product.evidence.split(" | ")]
    names = {title_key(value) for key, separator, value in fields
             if separator and key.casefold() in NAME_FIELDS}
    if len(names) != 1:
        return None
    name = names.pop()
    kind = " ".join(title_key(value) for key, _, value in fields
                    if key.casefold() in {"kind", "categorie", "producttype"})
    canonical = ALIASES.get(name)
    if WORK_POCKETS.fullmatch(name) or (name == "broek" and WORK_TROUSERS.search(kind)):
        canonical = "werkbroek"
    if not canonical:
        return None
    evidence = NEGATED_VISIBILITY.sub("", product.evidence.casefold())
    if canonical == "polo" and CONTRAST_COLOR.search(evidence) and not MAIN_VISIBILITY.search(evidence):
        return None
    rewritten = " | ".join(
        f"{key}{separator}{canonical if key.casefold() in NAME_FIELDS else value}"
        for key, separator, value in fields
    )
    return exact_garment_name(catalog, replace(product, evidence=NEGATED_VISIBILITY.sub("", rewritten.casefold())), None)
