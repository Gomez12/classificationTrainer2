"""Require consistent claims about the hardware variant actually sold."""

import re

from certified_hardware import CertifiedHardware, RATING, source_fields
from product_names import DESCRIPTION_FIELDS, TITLE_FIELDS


REVERSED_KEY = re.compile(r"\b(?:keersleutel\w*|omkeerbare\s+sleutel\w*)\b")
STANDARD_KEY = re.compile(r"\b(?:conventione(?:el|le)|stiftsleutel\w*|standaard\s+sleutelprofiel)\b")
KEY_OR_KNOB = re.compile(r"\b(?:keersleutel\w*|omkeerbare\s+sleutel\w*|knop\w*|stiftsleutel\w*)\b")
OPTIONAL = re.compile(r"\b(?:optione(?:el|le)|soms|ofwel|op aanvraag|naar keuze|afhankelijk van"
                      r"|alternatieve uitvoering|ook leverbaar|verkrijgbaar met|voor de (?:serie|reeks))\b")
CHOICE = re.compile(r"\b(?:of|ofwel|dan wel|respectievelijk)\b")
NEGATIVE_BEARING = re.compile(r"\b(?:nylon\w*|glijlager\w*|schijflager\w*|geen enkel lager|geen lager"
                              r"|zonder lager|geen kogellager\w*|zonder kogellager\w*|geen|onbekend)\b")

VARIANT_FIELDS = TITLE_FIELDS | DESCRIPTION_FIELDS | {
    "specificationheader", "soort profielcilinder", "sleuteltype", "knopmodel",
}
BEARING_FIELDS = {"lagering", "type lagering", "materiaal scharnierlagering"}
CERTIFICATION_TEXT = TITLE_FIELDS | DESCRIPTION_FIELDS | {
    "specificationheader", "skg", "keurmerk", "certificaat", "certification", "normering",
    "keurmerk profielcilinder",
}


def profile_is_clear(fields):
    variants = [text for field in VARIANT_FIELDS for text in fields.get(field, ())]
    reverse = any(REVERSED_KEY.search(text) for text in variants)
    standard = any(STANDARD_KEY.search(text) for text in variants)
    if reverse and standard:
        return False
    for text in variants:
        if KEY_OR_KNOB.search(text) and OPTIONAL.search(text):
            return False
        for match in CHOICE.finditer(text):
            left = text[max(0, match.start() - 42):match.start()]
            right = text[match.end():match.end() + 42]
            if KEY_OR_KNOB.search(left) and KEY_OR_KNOB.search(right):
                return False
    return True


class ScopedCertifiedHardware(CertifiedHardware):
    def choose(self, product):
        leaf = super().choose(product)
        if leaf is None:
            return None
        fields = source_fields(product.evidence)
        for name in CERTIFICATION_TEXT:
            if any(OPTIONAL.search(text) and RATING.search(text) for text in fields.get(name, ())):
                return None
        if leaf in self.options_for_hinges and any(
                NEGATIVE_BEARING.search(text) for name in BEARING_FIELDS for text in fields.get(name, ())):
            return None
        if leaf not in self.options_for_hinges and not profile_is_clear(fields):
            return None
        return leaf

    def __init__(self, catalog):
        super().__init__(catalog)
        self.options_for_hinges = {path for (name, _), path in self.options.items() if name == "kogellagerscharnier"}
