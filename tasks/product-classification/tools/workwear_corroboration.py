"""Corroborate the sold garment using the primary clauses of independent article fields."""

import re
from unicodedata import normalize

from localized_workwear import LocalizedWorkwear


EVIDENCE_FIELDS = {"description", "omschrijving", "omschrijvingartikel", "beschreibung",
                   "specification", "specificationheader", "specificatie"}
ROLE_WORDS = {
    "werkbroek": ("pantalon", "bundhose", "arbeitshose", "hose", "work trousers",
                  "worker trousers", "trades trousers", "trousers with", "werkstatthose", "werkbroek"),
    "amerikaanse overall": ("salopette", "latzhose", "bib trousers", "bib overalls", "bib and brace",
                            "amerikaanse overall", "overall met bretels"),
    "werkjack": ("veste de travail", "veste d atelier", "blouson", "jacke", "arbeitsjacke", "work jacket",
                 "zip front work jacket", "werkjack", "werkjas"),
    "thermojack": ("veste thermique", "blouson isolant", "blouson rembourré", "insulated work jacket",
                   "insulated jacket", "thermojacke", "thermojas", "thermojack", "gevoerd werkjack"),
    "bodywarmer": ("gilet", "veste sans manches", "body warmer", "bodywarmer", "arbeitsweste"),
    "polo": ("polo", "polohemd", "poloshirt", "kragenhemd", "collared polo", "button front neck polo"),
    "t-shirt": ("t shirt", "maillot de travail", "chemise de travail", "crew neck work t shirt",
                "kurzarmshirt", "shirt aus"),
    "sweater": ("sweatshirt", "sweater", "sweat", "pull", "work sweatshirt", "werktrui"),
    "hoodie": ("hoodie", "sweat", "hooded sweatshirt", "pull on work hoodie",
               "pullover with a stitched hood", "haut de travail à enfiler avec capuche"),
}
INTRO = {"the", "a", "an", "de", "het", "een", "le", "la", "un", "une", "der", "die", "das", "ein", "eine",
         "complete", "complet", "ordinary", "basic", "single", "lightweight", "zipped", "general", "workshop",
         "staff", "full", "length", "long", "standard", "light", "wollene", "leichte", "kurzärmliges",
         "lange", "léger", "respirant", "sleeveless", "high", "visibility", "woven", "dark", "dunkle"}
ALNUM_CODE = re.compile(r"[0-9]+[a-z0-9]*(?:[-./][a-z0-9]+)*[-_]*", re.I)


def phrase(value):
    normalized = normalize("NFKC", value).casefold().replace("‑", "-")
    return " ".join(re.findall(r"[^\W_]+", normalized))


def supports_role(canonical, fields):
    brands = {phrase(value) for key, marker, value in fields
              if marker and key.casefold() in {"brand", "merk", "marque", "marke"} and len(value) <= 64}
    role_phrases = tuple(phrase(value) for value in ROLE_WORDS.get(canonical, ()))
    for key, separator, value in fields:
        if not separator or (key.casefold() not in EVIDENCE_FIELDS and not key.casefold().startswith("specification ")):
            continue
        value = value[:120].strip("[ ")
        first, _, rest = value.partition(" ")
        if ALNUM_CODE.fullmatch(first):
            value = rest
        elif "_" in first and ALNUM_CODE.fullmatch(first.partition("_")[0]):
            value = first.partition("_")[2] + " " + rest
        title = phrase(value)
        for brand in sorted(brands, key=lambda value: (-len(value), value)):
            if title.startswith(brand + " "):
                title = title.removeprefix(brand + " ")
                break
        words = title.split()
        while words and words[0] in INTRO:
            words.pop(0)
        head = " ".join(words)
        if any(head == role or head.startswith(role + " ") for role in role_phrases):
            return True
    return False


class ConfirmedWorkwear(LocalizedWorkwear):
    """Require separate sold-item evidence before resolving a leaf directly."""

    def __init__(self, catalog):
        super().__init__(catalog)
        self.canonical = {leaf: kind for (kind, _, _), leaves in self.leaves.items() for leaf in leaves}

    def choose(self, product):
        leaf = super().choose(product)
        if leaf:
            fields = [item.partition(": ") for item in product.evidence.split(" | ")]
            if supports_role(self.canonical[leaf], fields):
                return leaf
        return None
