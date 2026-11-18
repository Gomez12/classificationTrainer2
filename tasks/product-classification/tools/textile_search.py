"""Resolve exact textile composition against ordinary and high-visibility clothing leaves."""

from functools import lru_cache
import re
from unicodedata import combining, normalize


FIBERS = {
    alias: fiber
    for fiber, aliases in {
        "cotton": "katoen cotton baumwolle coton",
        "polyester": "polyester",
        "polyamide": "polyamide polyamid",
        "elastane": "elastaan elastane elasthan elastan",
        "lyocell": "lyocell",
        "cordura": "cordura",
        "nylon": "nylon",
        "modacrylic": "modacryl modacrylic modacrylique",
        "viscose": "viscose viskose",
        "wool": "wol wool wolle laine",
        "acrylic": "acryl acrylate acrylic acrylique",
        "siopor": "siopor",
        "pvc": "pvc",
        "polyurethane": "polyurethaan polyurethane polyurethan",
    }.items()
    for alias in aliases.split()
}
FIELDS = {
    "materiaal", "stof", "hoofdstof", "stofsamenstelling", "materiaalsamenstelling", "material", "textile",
    "fabric composition", "fabric", "werkstoff", "obermaterial", "matière", "composition",
}
DESCRIPTORS = {"name", "naam", "articlename", "description", "omschrijving", "beschreibung"}
SIGNAL = re.compile(r"\b(?:20471|signaalkleding|fluorescerend\w*|hi[- ]vis\w*|high[- ]visibility)\b", re.IGNORECASE)
SPECIAL = re.compile(
    r"\b(?:afritsba(?:ar|r)\w*|removable legs|zip[- ]off|winter\w*|heated|beheiz\w*|verwarmd\w*|"
    r"flame[- ]retardant|vlamvertragend\w*|antistati\w*|esd|zaagbescherming|kettingzaag\w*)\b",
    re.IGNORECASE,
)
GARMENTS = {
    "werkbroek": ("7819/7830/8190", r"werkbroek\w*|servicebroek\w*|berufshose\w*|arbeitshose\w*|work trousers"),
    "t-shirt": ("7819/7830/8297", r"(?:werk[- ]?)?t[- ]?shirt\w*"),
    "sweater": ("7819/7830/8264", r"(?:signaal)?sweater\w*|sweatshirt\w*|signaaltrui\w*"),
    "regenjas": ("7819/7830/8022", r"regenja[cs]\w*|rain jacket\w*|regenjacke\w*|veste de pluie"),
    "amerikaanse overall": ("7819/7830/8228", r"amerikaa\w+ (?:overall|werkpak)\w*|werkoverall met bretels|tuinbroek\w*|bib (?:overall|trouser)\w*|latzhose\w*|salopette\w*"),
    "bodywarmer": ("7819/7830/8174", r"bodywarmer\w*|mouwloos werkvest|werkvest zonder mouwen|vest zonder mouwen|sleeveless work vest"),
    "overhemd": ("7819/7830/8277", r"(?:werk|service)?overhem\w*|werkhem\w*|work shirt\w*|arbeitshemd\w*|chemise de travail"),
}
PATTERNS = {key: re.compile(r"\b(?:" + value[1] + r")\b", re.IGNORECASE) for key, value in GARMENTS.items()}
SIGNAL_PARENT = "7819/7830/7831"


def composition(text):
    folded = normalize("NFKD", text.casefold())
    plain = "".join(char for char in folded if not char.isdigit() and not combining(char))
    words = re.findall(r"[^\W_]+", plain)
    materials = [FIBERS.get(word) for word in words if word not in {"en", "und", "et", "and", "mix"}]
    return frozenset(materials) if materials and None not in materials else None


@lru_cache(maxsize=4)
def textile_index(catalog):
    unique, conflicts = {}, set()
    for leaf in catalog.leaves:
        parent = leaf.rsplit("/", 1)[0]
        name, _, modifier = catalog.nodes[leaf].get("nl-NL", "").casefold().partition(",")
        if name not in GARMENTS or parent not in {GARMENTS[name][0], SIGNAL_PARENT}:
            continue
        fibers = composition(modifier)
        if not fibers:
            continue
        key = (parent, name, fibers)
        if key in unique:
            conflicts.add(key)
        unique[key] = leaf
    return {key: leaf for key, leaf in unique.items() if key not in conflicts}


def textile_candidate(catalog, product):
    descriptions, materials = [], []
    for chunk in product.evidence.split(" | "):
        field, _, value = chunk.partition(": ")
        if field.casefold() in FIELDS:
            materials.append(composition(value))
        elif field.casefold() in DESCRIPTORS:
            descriptions.append(value)
    if not materials or None in materials or len(set(materials)) != 1:
        return None
    evidence = " ".join(descriptions)
    if SPECIAL.search(evidence):
        return None
    matches = [name for name, pattern in PATTERNS.items() if pattern.search(evidence)]
    if len(matches) != 1:
        return None
    name = matches[0]
    parent = SIGNAL_PARENT if SIGNAL.search(evidence) else GARMENTS[name][0]
    return textile_index(catalog).get((parent, name, materials[0]))
