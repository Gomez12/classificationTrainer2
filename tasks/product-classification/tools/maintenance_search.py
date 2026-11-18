"""Resolve explicit maintenance product function and application against catalog labels."""

from collections import defaultdict
from functools import lru_cache
import re


def terms(expression):
    return re.compile(r"\b(?:" + expression + r")\b", re.IGNORECASE)


LABEL_FIELDS = {"name", "naam", "articlename", "description", "omschrijving", "beschreibung"}
DELIVERY_FIELDS = {"applicator", "verpakking", "package", "darreichung", "vorm", "delivery"}
ACCESSORY = terms(r"spuitkop\w*|nozzle\w*|vetslang\w*|grease gun hose|ersatzdüse\w*|replacement cap|lege spuitbus")
CLEAN = terms(r"reinig\w*|ontvet\w*|clean\w*|reiniger\w*|nettoy\w*|dégraiss\w*")
LUBE = terms(r"smeer\w*|lubric\w*|schmier\w*|schmiermittel\w*")
SPRAY = terms(r"spuitbus\w*|aerosol\w*|sprüh\w*|spray\w*")
HANDS = terms(r"handrein\w*|handwas\w*|hand cleaner\w*|hände|handen|mains|hand wash")
GREASE = terms(r"vet|smeervet|grease|fett|schmierfett")
OIL = terms(r"olie|oil|öl|huile|smeerolie")
NEGATED_FORM = re.compile(r"\b(?:geen|keine?m?|not a|not an|sans)\s+(?:pasta|paste|gel|aerosol|spuitbus)\b", re.IGNORECASE)


ALIASES = {
    "Contactspray": terms(r"contactspray|kontaktspray|contact cleaner|nettoyant contacts"),
    "Remmenreiniger": terms(r"remmenreiniger|remdelenreiniger|brake cleaner|bremsenreiniger|nettoyant freins"),
    "Velgenreiniger": terms(r"velgenreiniger|wheel rim cleaner|felgenreiniger|nettoyant jantes"),
    "Siliconenspray": terms(r"siliconenspray|silicone spray|silikonspray|spray silicone"),
    "Kettingspray": terms(r"kettingspray|chain lubricant spray|kettenspray"),
    "Kettingzaagolie": terms(r"kettingzaagolie|zaagketting smeerolie|chainsaw oil|sägekettenöl"),
    "Naaimachineolie": terms(r"naaimachineolie|sewing[- ]machine oil|nähmaschinenöl"),
    "Ruitensproeiervloeistof": terms(r"ruitensproeiervloeistof|windshield washer fluid|scheibenwaschflüssigkeit|liquide lave-glace"),
    "Koperpasta": terms(r"koperpasta|copper assembly paste|kupferpaste"),
    "Multispray": terms(r"multispray|multi[- ]purpose maintenance aerosol|multi[- ]purpose lubricant spray"),
    "Spuitvet": terms(r"spuitvet|aerosol grease|sprühfett"),
}


@lru_cache(maxsize=4)
def maintenance_index(catalog):
    candidates = defaultdict(list)
    for leaf in catalog.leaves:
        if leaf.startswith("6952/"):
            label = catalog.nodes[leaf].get("nl-NL", "")
            candidates[label].append(leaf)
    return {label: leaves[0] for label, leaves in candidates.items() if len(leaves) == 1}


def specific_labels(identity, delivery):
    evidence = NEGATED_FORM.sub("", identity)
    form = " ".join((evidence, NEGATED_FORM.sub("", delivery)))
    proposals = {label for label, pattern in ALIASES.items() if pattern.search(evidence)}
    if CLEAN.search(evidence):
        for label, object_pattern in (
            ("Contactspray", r"elektrisch\w* contacten|electrical contacts|elektrische kontakte|contacts électriques"),
            ("Remmenreiniger", r"remklauw\w*|remschij\w*|brake discs?|brake calipers?|bremsklotz\w*"),
            ("Velgenreiniger", r"velg\w*|wheel rims?|jantes?"),
        ):
            if terms(object_pattern).search(evidence):
                proposals.add(label)
    if HANDS.search(evidence):
        for label, form_pattern in (
            ("Handreiniger pasta", r"pasta|paste|pâte"),
            ("Handreiniger gel", r"gel"),
            ("Handreiniger crème", r"creme|crème|cream"),
        ):
            if terms(form_pattern).search(form):
                proposals.add(label)
    if SPRAY.search(form):
        if GREASE.search(evidence):
            proposals.add("Spuitvet")
        if LUBE.search(evidence) and terms(r"siliconen\w*|silicone\w*|silikon\w*").search(evidence):
            proposals.add("Siliconenspray")
        if LUBE.search(evidence) and terms(r"aandrijfketting\w*|open ketting\w*|drive chains?").search(evidence):
            proposals.add("Kettingspray")
    elif GREASE.search(evidence) and LUBE.search(evidence) and terms(r"cartridge|vetpatroon\w*|kartusche\w*").search(form):
        proposals.add("Smeervet")
    if OIL.search(evidence) and terms(r"kettingzaag\w*|chainsaw\w*|motorsäge\w*").search(evidence) and not SPRAY.search(form):
        proposals.add("Kettingzaagolie")
    if terms(r"ruitensproeier\w*|windshield washer").search(evidence) and terms(r"reservoir|recharge").search(evidence):
        proposals.add("Ruitensproeiervloeistof")
    if terms(r"montagepasta|assembly paste|montagepaste").search(evidence) and terms(r"koper\w*|copper").search(evidence):
        proposals.add("Koperpasta")
    return proposals


def maintenance_candidate(catalog, product):
    identity, delivery = [], []
    for chunk in product.evidence.split(" | "):
        field, _, value = chunk.partition(": ")
        if field.casefold() in LABEL_FIELDS:
            identity.append(value)
        elif field.casefold() in DELIVERY_FIELDS:
            delivery.append(value)
    evidence = " ".join(identity)
    if not evidence or ACCESSORY.search(evidence):
        return None
    labels = specific_labels(evidence, " ".join(delivery))
    if len(labels) != 1:
        return None
    return maintenance_index(catalog).get(labels.pop())
