"""Check whether an existing candidate has corroborated standard and material evidence."""

import re

from explicit_review import ExplicitReview
from product_names import DESCRIPTION_FIELDS, TITLE_FIELDS
from role_retrieval import words
from standard_evidence import qualifiers
from technical_retrieval import STANDARD, standard_keys


STANDARD_FIELDS = {"standard", "standards", "standardization", "norm", "normes", "norme", "normalisation",
                   "norma", "normierung", "normung", "dinnorm", "norme din", "din", "iso", "norme iso",
                   "en", "norme en", "certificate", "certification", "certificaat"}
TRAIT_FIELDS = {"material", "main material", "materiaal", "matière", "matiere", "matériel", "materiel",
                "matériau", "matériau/qualité", "werkstoff", "surface", "surface finish", "finish", "afwerking",
                "oberfläche", "protection de surface", "materialqualität"}
HOST = re.compile(r"\b(?:compatibl\w*|kompatibl\w*|fits only|replacement part|nur passend|"
                  r"pièce de rechange|fitting guide|vergleichstabelle|illustrat\w*|reference example)\b", re.I)
SCHEMES = {"din", "norme din", "dinnorm", "iso", "norme iso", "en", "norme en"}
NUMERIC_STANDARD = re.compile(r"[0-9]{2,6}(?:[-/][0-9]{1,5})?[a-z]?", re.I)


def declared(evidence):
    codes, traits, roles = set(), set(), []
    for text in evidence.split(" | "):
        key, marker, value = text.partition(": ")
        if not marker:
            continue
        key = key.casefold()
        value = value.strip()
        if key in STANDARD_FIELDS:
            if key in SCHEMES and NUMERIC_STANDARD.fullmatch(value):
                scheme = "din" if key == "dinnorm" else key.split()[-1]
                value = f"{scheme} {value}"
            codes.update(standard_keys(value))
        elif key in TRAIT_FIELDS:
            traits.update(qualifiers(value.casefold()))
        elif key in TITLE_FIELDS | DESCRIPTION_FIELDS:
            roles.append(value[:180])
    return codes, traits, roles



class TypedStandardGate:
    def __init__(self, catalog):
        self.guard = ExplicitReview()
        self.rules = {}
        for leaf in catalog.leaves:
            labels = catalog.nodes[leaf]
            variant = labels.get("nl-NL", "")
            codes = standard_keys(variant)
            traits = qualifiers(variant.casefold())
            if not codes or not traits:
                continue
            heads = set()
            for description in labels.values():
                head = words(STANDARD.sub("", description.partition(",")[0]))
                if head and len(head[0]) >= 3:
                    heads.add(head[0])
            if heads:
                self.rules[leaf] = (codes, frozenset(traits), heads)

    def supports(self, product, leaf):
        if product.reason or leaf not in self.rules or self.guard.choose(product):
            return False
        codes, material, heads = self.rules[leaf]
        stated_codes, stated_material, roles = declared(product.evidence)
        if not stated_codes or not roles or any(HOST.search(role) for role in roles):
            return False
        if not codes & stated_codes or not material <= stated_material:
            return False
        incompatible = stated_material & {"stainless", "steel", "brass", "copper", "aluminium"}
        if len(incompatible) > 1:
            return False
        if any(sum(known == scheme for known, _ in stated_codes) > 1 for scheme, _ in codes):
            return False
        return any(heads.intersection(words(role)[:6]) for role in roles)
