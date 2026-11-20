"""Resolve supported multilingual workwear titles with explicit fabric evidence."""

from collections import defaultdict
import re
from unicodedata import normalize

from explicit_review import ExplicitReview
from textile_search import composition


WORKWEAR_BRANCH = "7819/7830/"
SIGNAL_PARENT = "7819/7830/7831"
NAME_KEYS = {"name", "naam", "articlename", "productname", "article name", "designation", "bezeichnung"}
FABRIC_KEYS = {"stofsamenstelling", "samenstelling stof", "fabric composition", "textile composition",
               "composition tissue", "composition tissu", "composition textile", "materialzusammensetzung",
               "gewebezusammensetzung", "tissu", "stof", "fabric"}
TYPE_ALIASES = {
    "pantalon de travail": "werkbroek",
    "pantalon de service": "werkbroek",
    "pantalon avec poches aux genoux": "werkbroek",
    "pantalon avec poches sur les cuisses": "werkbroek",
    "salopette américaine": "amerikaanse overall",
    "salopette américaine avec poches aux genoux": "amerikaanse overall",
    "veste de travail": "werkjack",
    "blouson de travail": "werkjack",
    "veste thermique": "thermojack",
    "veste sans manches": "bodywarmer",
    "gilet thermique": "bodywarmer",
    "polo à manches longues": "polo",
    "t-shirt à manches longues": "t-shirt",
    "sweatshirt": "sweater",
    "sweat à capuche": "hoodie",
    "hoodie": "hoodie",
    "arbeitshose": "werkbroek",
    "latzhose": "amerikaanse overall",
    "arbeitsjacke": "werkjack",
    "berufsjacke": "werkjack",
    "polohemd": "polo",
    "work trousers": "werkbroek",
    "work jacket": "werkjack",
    "bib overalls": "amerikaanse overall",
    "polo shirt": "polo",
    "polo": "polo",
    "t-shirt": "t-shirt",
}
COMPOSITION_TERMS = re.compile(r"\b(?:élasthanne|élasthane|elasthanne|elasthane|recyclé(?:e|es|s)?|recycled|gerecycled)\b", re.I)
SPECIAL = re.compile(
    r"\b(?:antistati\w*|anti.stati\w*|esd|cleanroom|salle blanche|salle propre|antiflamme|ignifug\w*|"
    r"vlamvertrag\w*|flame retard\w*|anti.coupur\w*|soudeur|laswerk|chainsaw|hivern\w*|"
    r"winter\w*|chauffan\w*|beheiz\w*|heated|multi.norm|résistan\w* aux acides|arc électrique)\b", re.I,
)
NON_GARMENT = re.compile(
    r"\b(?:accessoires? pour|compatible avec|compatible with|for use with|suitable for|"
    r"nur passend|ersatzteil|uitsluitend voor|alleen geschikt voor|hoes voor|"
    r"protection de rechange|pièce de remplacement)\b", re.I,
)
SIGNAL = re.compile(
    r"\b(?:20471|haute visibilité|hoch sichtbar|high.visibility|signaalkleding|hi.vis)\b", re.I,
)
NEGATED_SIGNAL = re.compile(
    r"\b(?:sans|no|not|zonder|geen|kein\w*|nicht)\b.{0,16}\b(?:20471|haute visibilité|"
    r"high.visibility|signaalkleding|hi.vis)\b", re.I,
)
SIGNAL_PARENT_MARK = re.compile(r"brandvertrag|esd|cleanroom|multi.norm|signaalkleding|snijbescherm|las-", re.I)


def compact_name(value):
    value = normalize("NFKC", value).casefold()
    return " ".join(value.replace("‑", "-").split()).strip(" .,;")


def fibers(text):
    def normalized(match):
        return "elastaan" if match.group().casefold().startswith(("élas", "elas")) else ""
    return composition(COMPOSITION_TERMS.sub(normalized, text))


class LocalizedWorkwear:
    def __init__(self, catalog):
        self.review = ExplicitReview()
        self.leaves = defaultdict(set)
        for leaf in catalog.leaves:
            if not leaf.startswith(WORKWEAR_BRANCH):
                continue
            name, _, modifier = catalog.nodes[leaf]["nl-NL"].partition(",")
            canonical = compact_name(name)
            parent = leaf.rsplit("/", 1)[0]
            protection = catalog.nodes[parent]["nl-NL"]
            if (fiber := fibers(modifier)) and (parent == SIGNAL_PARENT or not SIGNAL_PARENT_MARK.search(protection)):
                self.leaves[canonical, fiber, parent == SIGNAL_PARENT].add(leaf)

    def choose(self, product):
        if product.reason:
            return None
        parts = [item.partition(": ") for item in product.evidence.split(" | ")]
        titles = {compact_name(value) for key, found, value in parts if found and key.casefold() in NAME_KEYS}
        if len(titles) != 1:
            return None
        title = next(iter(titles))
        canonical = TYPE_ALIASES.get(title)
        if title in {"veste", "jack", "jacket"}:
            kinds = {compact_name(value) for key, found, value in parts if found and key.casefold() == "kind"}
            if kinds & {"vestes thermiques", "thermal jackets", "thermojassen"}:
                canonical = "thermojack"
        if canonical is None:
            return None
        if self.review.choose(product):
            return None
        if NON_GARMENT.search(product.evidence) or SPECIAL.search(product.evidence) or NEGATED_SIGNAL.search(product.evidence):
            return None
        material = {fibers(value) for key, found, value in parts if found and key.casefold() in FABRIC_KEYS}
        if len(material) != 1 or None in material:
            return None
        labels = self.leaves.get((canonical, material.pop(), bool(SIGNAL.search(product.evidence))), ())
        return next(iter(labels)) if len(labels) == 1 else None
