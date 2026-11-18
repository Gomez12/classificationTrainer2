"""Match the primary garment name and complete composition to a catalog variant."""

from collections import defaultdict
from functools import lru_cache
import re

from textile_search import FIELDS, SIGNAL, composition


NAME_FIELDS = {"name", "naam", "articlename", "productname", "productnaam"}
DESCRIPTION_FIELDS = {"description", "omschrijving", "beschreibung"}
GENERIC_NAMES = {"werkuitvoering", "magazijnartikel", "uitvoering voor de werkplaats"}
TYPE_ALIASES = {
    "servicebroek": "werkbroek",
    "werkpolo": "polo",
    "werkhemd": "overhemd",
    "werktrui": "sweater",
    "mouwloos werkvest": "bodywarmer",
    "werkjack": "werkjas",
    "werkshirt met korte mouwen": "t-shirt",
    "werkshort": "short",
    "werkpak met bretels": "amerikaanse overall",
}
SIGNAL_PARENT = "7819/7830/7831"
PROTECTIVE = re.compile(r"brandvertrag|cleanroom|multi.norm|signaalkleding|snijbescherm", re.I)
FLAME = re.compile(r"\bvlamvertragende? uitvoering\b|\bflame.retardant\b", re.I)
CLEANROOM = re.compile(r"^cleanroom.uitvoering\b|[.!?]\s*cleanroom.uitvoering\b", re.I)


def primary_names(product):
    names, descriptions = [], []
    for chunk in product.evidence.split(" | "):
        field, _, value = chunk.partition(": ")
        if field.casefold() in NAME_FIELDS:
            head = value.partition(",")[0].casefold().strip()
            if head not in GENERIC_NAMES:
                names.append(head)
        elif field.casefold() in DESCRIPTION_FIELDS:
            descriptions.append(re.split(r"[.!?]", value, maxsplit=1)[0].partition(",")[0].casefold().strip())
    return {TYPE_ALIASES.get(value, value) for value in names or descriptions if value}


@lru_cache(maxsize=4)
def composition_candidates(catalog):
    by_name = defaultdict(list)
    for leaf in catalog.leaves:
        if not leaf.startswith("7819/7830/"):
            continue
        head, _, modifier = catalog.nodes[leaf].get("nl-NL", "").casefold().partition(",")
        if fibers := composition(modifier):
            by_name[head.strip()].append((leaf, fibers))
    return dict(by_name)


def applicable_family(catalog, leaf, evidence):
    parent = leaf.rsplit("/", 1)[0]
    family = catalog.nodes[parent].get("nl-NL", "")
    if SIGNAL.search(evidence):
        return parent == SIGNAL_PARENT
    if FLAME.search(evidence):
        return "brandvertrag" in family.casefold()
    if CLEANROOM.search(evidence):
        return "cleanroom" in family.casefold()
    return not PROTECTIVE.search(family)


def exact_garment_name(catalog, product, existing):
    names = primary_names(product)
    known_names = composition_candidates(catalog)
    names = {name for name in names if name in known_names}
    if len(names) != 1:
        return existing if not names else None
    name = names.pop()
    materials = {
        composition(value)
        for chunk in product.evidence.split(" | ")
        for field, _, value in (chunk.partition(": "),)
        if field.casefold() in FIELDS
    }
    if len(materials) != 1 or None in materials:
        return existing
    fibers = materials.pop()
    supported = [leaf for leaf, values in known_names[name]
                 if values == fibers and applicable_family(catalog, leaf, product.evidence)]
    if len(supported) == 1:
        return supported[0]
    selected_name = catalog.nodes[existing]["nl-NL"].casefold().partition(",")[0] if existing else None
    return existing if not existing or selected_name == name else None
