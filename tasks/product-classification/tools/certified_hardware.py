"""Identify an explicitly rated door-hardware variant in the official catalog."""

from collections import defaultdict
import re

from product_names import DESCRIPTION_FIELDS, TITLE_FIELDS, normalized_name


RATING = re.compile(r"\bskg\s*(\*{1,3}(?!\*)|[123]\b)", re.IGNORECASE)
CERTIFICATE_FIELDS = {"keurmerk", "skg", "certificaat", "certification", "normering", "keurmerk profielcilinder"}
COMPATIBILITY_TITLE = re.compile(r"\b(?:onderdeel|toebehoren|montagebout|schroef|sluitplaat|passend|"
                                 r"geschikt voor|compatibel|voor een|afdekking|setje)\b", re.IGNORECASE)
BALL_BEARING = re.compile(r"\b(?:kogellager(?:s|ing)?|kogellagerscharnier\w*)\b", re.IGNORECASE)
CYLINDER = re.compile(r"^(?:euro[- ]?)?profiel(?: knop)?cilinder\s+dubbel\b")
DOUBLE_ROLE = re.compile(r"\b(?:dubbele profielcilinder|cilinder dubbel)\b")
KNOB = re.compile(r"\b(?:knop|knopcilinder|knopzijde|knopmodel|knopbediend)\b")
REVERSIBLE = re.compile(r"\bkeersleutel(?:systeem|bediend)?\b")
UNCERTAIN_VARIANT = re.compile(r"\b(?:niet|geen|zonder|optioneel|optionele|uitsluitend|ook leverbaar|verkrijgbaar)\b"
                               r"(?:\W+\w+){0,3}\W+(?:knop|knopmodel|knopzijde|keersleutel(?:systeem)?)\b")
STANDARD_HARDWARE = {"profielcilinder dubbel", "profiel knopcilinder dubbel", "kogellagerscharnier",
                     "profielcilinder dubbel, keersleutel bediend", "profiel knopcilinder dubbel, keersleutel bediend"}


def is_tabular_article(product):
    return product.location.startswith("row:") and product.source.rsplit("!", 1)[-1].casefold().endswith((".txt", ".tsv"))


def ratings(value):
    result = set()
    for match in RATING.finditer(value):
        before = value[max(0, match.start() - 16):match.start()]
        if re.search(r"\b(?:geen|zonder|niet|not|no)\b", before, re.IGNORECASE):
            continue
        text = match[1]
        result.add(len(text) if text.startswith("*") else int(text))
    return result


def source_fields(evidence):
    result = defaultdict(list)
    for part in evidence.split(" | "):
        name, separator, value = part.partition(": ")
        if separator and value:
            result[name.casefold().strip()].append(normalized_name(value))
    return result


def supported_role(fields):
    names = [text for key in TITLE_FIELDS | DESCRIPTION_FIELDS for text in fields.get(key, ())]
    if not names or any(COMPATIBILITY_TITLE.search(text[:100]) for text in names):
        return None
    if any(CYLINDER.match(text) for text in names):
        variants = [text for values in fields.values() for text in values]
        if any(re.search(r"\b(?:gevaarfunctie|nood[- ]?en[- ]?gevarenfunctie|paniekfunctie)\b", text)
               for text in variants) or any(UNCERTAIN_VARIANT.search(text) for text in variants):
            return None
        role_fields = fields.get("soort profielcilinder", ())
        if (any(re.search(r"\b(?:half|enkel|enkele|halve)\b", text) for text in role_fields)
                or any(COMPATIBILITY_TITLE.search(text) for text in role_fields)):
            return None
        a = fields.get("lengte zijde a") or fields.get("lengte zijde (a)")
        b = fields.get("lengte zijde b") or fields.get("lengte zijde (b)")
        knob_sides = fields.get("lengte zijde zonder knop") and fields.get("lengte knopzijde")
        declared_double = any(DOUBLE_ROLE.search(text) for text in role_fields)
        if not ((a and b) or knob_sides or declared_double):
            return None
        knob = (knob_sides or any(KNOB.search(text) for text in [*names, *role_fields])
                or any(re.search(r"\w", text) and text not in {"n.v.t", "nee", "geen", "onbekend", "0"}
                       for text in fields.get("knopmodel", ())))
        key_fields = [*names, *fields.get("sleuteltype", ()), *fields.get("specificationheader", ())]
        reversible = any(REVERSIBLE.search(text) for text in key_fields)
        if reversible and any("conventioneel" in text for text in key_fields):
            return None
        name = "profiel knopcilinder dubbel" if knob else "profielcilinder dubbel"
        return f"{name}, keersleutel bediend" if reversible else name
    if any(re.match(r"^(?:vh\s+)?kogellagerscharnier\b|^veiligheidsscharnier\b.*?\bkogellager\b", text)
           for text in names) and any(BALL_BEARING.search(text) for text in fields.get("lagering", ())):
        return "kogellagerscharnier"
    return None


class CertifiedHardware:
    def __init__(self, catalog):
        options = defaultdict(set)
        for leaf in catalog.leaves:
            hierarchy = catalog.labels(leaf, "nl-NL")
            name = normalized_name(hierarchy[-1] or "")
            if name not in STANDARD_HARDWARE or hierarchy[0] != "Hang- en Sluitwerk":
                continue
            certificate = ratings(" ".join(label or "" for label in hierarchy))
            if len(certificate) == 1:
                options[name, next(iter(certificate))].add(leaf)
        self.options = {key: next(iter(values)) for key, values in options.items() if len(values) == 1}

    def choose(self, product):
        if product.reason or not is_tabular_article(product) or product.language.split("-", 1)[0] not in {"nl", "und"}:
            return None
        fields = source_fields(product.evidence)
        values = [text for key in CERTIFICATE_FIELDS for text in fields.get(key, ())]
        if not values:
            return None
        claims = set().union(*(ratings(value) for value in values))
        scope = TITLE_FIELDS | DESCRIPTION_FIELDS | {"specificationheader"}
        authoritative = set().union(*(ratings(text) for key in scope for text in fields.get(key, ())))
        if len(claims) != 1 or authoritative != claims:
            return None
        if role := supported_role(fields):
            return self.options.get((role, next(iter(claims))))
        return None
