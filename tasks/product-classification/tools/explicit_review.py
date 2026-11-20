"""Identify explicit missing or conflicting evidence about the sold article."""

import re

from product_names import DESCRIPTION_FIELDS, TITLE_FIELDS


MISSING = (
    r"\b(?:item|product|article|supplied part|sold variant|package contents)"
    r"(?:\s+(?:title|name|type|identity|description|designation|being sold))?"
    r"\s+(?:is|are|was|were|remain(?:s)?)\s+(?:not (?:identified|specified|recorded|stated)|"
    r"unidentified|unknown|missing|deleted|blank|illegible)\b",
    r"\b(?:no information|the (?:record|line|listing|invoice|dispatch note) does not)\b.{0,55}"
    r"\b(?:specify|specifies|identify|identifies)\b.{0,45}\b(?:supplied|sold|ordered)\b",
    r"\b(?:article|produit|pièce)\s+(?:livr[ée]e?\s+)?(?:sans (?:désignation|libellé)|"
    r"(?:est|reste)\s+(?:indétermin[ée]e?|inconnu[e]?|non identifié[e]?))\b",
    r"\b(?:libellé|intitulé|désignation|nature)\b.{0,40}\b(?:à fournir|de l['’]article|du produit)\b"
    r".{0,25}\b(?:manquant[e]?|illisible|vide|indétermin[ée]e?)\b",
    r"\b(?:omschrijving|artikelnaam|artikeltype|type van het onderdeel|geleverde artikel|leveringseenheid)"
    r"\b.{0,34}\b(?:ontbreekt|volgt|onbekend|niet (?:ingevuld|bevestigd|gespecificeerd|opgenomen))\b",
    r"\b(?:product|artikel|onderdeel)\b.{0,30}\b(?:blijft onbekend|is onbekend|is niet gespecificeerd)\b",
    r"\b(?:lieferumfang|lieferinhalt|lieferform|lieferposition|warenbezeichnung|artikelname|"
    r"gelieferte(?:s|r)? (?:teil|produkt|artikel))\b"
    r".{0,30}\b(?:unbekannt|fehlt|nicht (?:angegeben|erfasst|beschrieben))\b",
    r"\bwelches (?:teil|produkt|modell)\b.{0,44}\b(?:nicht angegeben|offen|fehlt)\b",
    r"\b(?:lieferposition|lieferumfang|lieferform)\b.{0,24}\bnoch (?:zu )?bestätig\w*\b",
)
ALTERNATIVES = (
    r"\b(?:may refer to|might refer to|could refer to|may be|either|both)\b.{0,75}\b(?:or|and)\b",
    r"\b(?:kann|könnte|entweder|wahlweise)\b.{0,65}\boder\b",
    r"\b(?:kan|ofwel|zowel|mogelijk|afhankelijk van)\b.{0,65}\bof\b",
    r"\b(?:pourrait|peut|soit|pouvait|si)\b.{0,65}\bou\b",
)
NO_RESOLUTION = (
    r"\b(?:unconfirmed|unknown|missing|blank|unrecorded|does not (?:identify|say|specify)|"
    r"no (?:confirmation|item type|identification)|leaves? (?:it|the) .*? open)\b",
    r"\b(?:onbekend|ontbreekt|niet bevestigd|staat niet|geen (?:keuze|aanduiding))\b",
    r"\b(?:manquant[e]?|non confirmé[e]?|indéterminé[e]?|ne (?:précise|confirme) pas)\b",
    r"\b(?:fehlt|unbekannt|lässt offen|nicht (?:angegeben|bestätigt|erfasst))\b",
)


def pattern(parts):
    return re.compile("|".join(f"(?:{part})" for part in parts), re.IGNORECASE)


MISSING_RE = pattern(MISSING)
ALTERNATIVES_RE = pattern(ALTERNATIVES)
NO_RESOLUTION_RE = pattern(NO_RESOLUTION)


class ExplicitReview:
    def choose(self, product):
        if product.reason:
            return None
        fields = []
        for entry in product.evidence.split(" | "):
            key, separator, value = entry.partition(": ")
            key = key.casefold()
            if not separator:
                fields.append(entry[:300])
            elif key in TITLE_FIELDS | DESCRIPTION_FIELDS or key.startswith("specification "):
                fields.append(value[:300])
        evidence = " ".join(fields)
        if not evidence:
            return None
        if ALTERNATIVES_RE.search(evidence) and NO_RESOLUTION_RE.search(evidence):
            return "ambiguous_product"
        if MISSING_RE.search(evidence):
            return "insufficient_information"
        return None
