"""Use corroborated fastener standards, finish and hardware features to resolve catalog leaves."""

from collections import defaultdict
from dataclasses import dataclass
import re

from explicit_review import ExplicitReview
from product_names import DESCRIPTION_FIELDS, TITLE_FIELDS
from standard_evidence import qualifiers
from technical_retrieval import STANDARD, overlaps_role, standard_keys, words
from typed_standard_gate import HOST, NUMERIC_STANDARD, SCHEMES, STANDARD_FIELDS, TRAIT_FIELDS


NORM_FIELDS = STANDARD_FIELDS | {"din 2", "din/iso", "din / iso", "norme din 2", "din norm", "norme iso/din"}
MATERIAL_FIELDS = TRAIT_FIELDS | {"usinage", "matière première", "bewerking", "beschichtung"}
FINISH_FIELDS = {"finition", "édition"}
COLOR_FIELDS = {"kleur", "couleur", "farbe", "color", "colour"}
DRIVE_FIELDS = {"dispositif de serrage", "empreinte", "type d'entraînement", "moteur d'entraînement",
                "aandrijving", "aandrijvingstype", "antrieb", "drive", "drive type", "conduire"}
HEAD_FIELDS = {"forme de la tête", "type de tête", "head shape", "head type", "kopvorm", "koptype", "kopfform"}
ROLE_FIELDS = {"type", "type de produit", "artikelsoort", "artikeltype", "product type", "produktart"}
FIELD_ALIASES = {"din-normering": "din", "iso-normering": "iso", "materiaal/kwaliteit": "materiaalkwaliteit",
                 "oppervlaktebescherming": "surface finish"}
MATERIALS = {"steel", "stainless", "brass", "copper", "aluminium"}
FINISHES = {"zinc", "hot zinc", "phosphate", "oxide", "coated", "plain"}
DRIVES = {
    "torx": r"\b(?:torx|tx(?:[ -]?\d{1,2})?|t[- ]?\d{1,2})\b",
    "inside_hex": r"\b(?:binnenzeskant|[iI]nbus|hexagon socket|sechskant innen|innensechskant|hexagonale creuse)\b",
    "inside_square": r"\b(?:binnenvierkant|internal square|square recess|intérieur carré|vierkant innen)\b",
    "outside_hex": r"\b(?:zeskant(?:tap)?bout|buitenzeskant|zeskantkop|external hex|hex heads?|"
                   r"tête hexagonale|außensechskant|sw[ -]?\d{1,2})\b",
    "phillips": r"\b(?:phillips|ph[ -]?\d{1,2})\b",
    "pozidriv": r"\b(?:pozidriv|pz[ -]?\d{1,2})\b",
    "slot": r"\b(?:zaagsnede|slotted|fente|schlitz)\b",
    "snake_eye": r"\b(?:snake eye|[œo]il de serpent|snake-eye)\b",
}
HEADS = {
    "countersunk": r"\b(?:platverzonken|verzonkenkop|fraisée?|countersunk|senkkopf)\b",
    "raised": r"\b(?:cilinderkop|bolkop|bombée|pan head|zylinderkopf)\b",
    "hex": r"\b(?:zeskant(?:tap)?bout|zeskantkop|tête hexagonale|hex heads?|sechskantkopf)\b",
}
DRIVE_PATTERNS = {name: re.compile(pattern, re.I) for name, pattern in DRIVES.items()}
HEAD_PATTERNS = {name: re.compile(pattern, re.I) for name, pattern in HEADS.items()}
ZINC_COLORS = {
    "yellow zinc": re.compile(r"\b(?:geel|jaune|gelb|yellow)\b", re.I),
    "black zinc": re.compile(r"\b(?:zwart|noire?|schwarz|black)\b", re.I),
    "blue zinc": re.compile(r"\b(?:blauw|bleue?|blau|blue)\b", re.I),
}
SELF_DRILLING = re.compile(r"\b(?:zelfborend\w*|self[- ]drill\w*|auto[- ]?(?:perceus|foreus|forant)\w*|"
                           r"selbstbohr\w*)\b", re.I)


def types(text, catalog):
    return {name for name, pattern in catalog.items() if pattern.search(text)}


def field_key(key):
    normalized = key.casefold().strip()
    return FIELD_ALIASES.get(normalized, normalized)


def traits(text):
    return qualifiers(re.sub(r"(?<=\d),(?=\d)", ".", text.casefold()))


def role_terms(text):
    terms = words(text)
    if SELF_DRILLING.search(text):
        terms.add("zelfborend")
    return terms


def explicit_standard(label, value, article_codes):
    direct = standard_keys(value)
    if direct or not NUMERIC_STANDARD.fullmatch(value):
        return direct
    if label in SCHEMES or label in {"din 2", "norme din 2", "din norm"}:
        scheme = next((name for name in ("din", "iso", "en") if name in label), None)
        return standard_keys(f"{scheme} {value}") if scheme else set()
    return {code for code in article_codes if code[1] == value.casefold()}


@dataclass(frozen=True)
class StandardLeaf:
    path: str
    codes: frozenset
    material: frozenset
    finish: frozenset
    color: frozenset
    grade: frozenset
    drive: frozenset
    head: frozenset
    role_words: frozenset


class StructuredStandard:
    def __init__(self, catalog):
        self.guard = ExplicitReview()
        self.index = defaultdict(set)
        for leaf in catalog.leaves:
            if catalog.labels(leaf, "nl-NL")[0] != "Bevestigingsmaterialen":
                continue
            localized = catalog.nodes[leaf]
            dutch = localized["nl-NL"]
            codes = frozenset(code for code in standard_keys(dutch) if code[0] in {"din", "iso"})
            disclosed = traits(dutch)
            if not codes or not disclosed & (MATERIALS | FINISHES):
                continue
            role = set().union(*(role_terms(STANDARD.sub("", label.partition(",")[0]))
                                 for label in localized.values()))
            color = types(dutch, ZINC_COLORS) if "zinc" in disclosed else set()
            entry = StandardLeaf(
                leaf, codes, frozenset(disclosed & MATERIALS), frozenset(disclosed & FINISHES),
                frozenset(color), frozenset(disclosed - MATERIALS - FINISHES), frozenset(types(dutch, DRIVE_PATTERNS)),
                frozenset(types(dutch, HEAD_PATTERNS)), frozenset(role),
            )
            for code in codes:
                self.index[code].add(entry)

    def choose(self, product):
        if product.reason or self.guard.choose(product):
            return None
        fields = defaultdict(list)
        for part in product.evidence.split(" | "):
            key, separator, value = part.partition(": ")
            if separator:
                fields[field_key(key)].append(value.strip())
        article = [value for key in TITLE_FIELDS | DESCRIPTION_FIELDS for value in fields[key]]
        raw_codes = set().union(*(standard_keys(value) for value in article))
        typed_codes = set().union(*(explicit_standard(key, value, raw_codes)
                                    for key in NORM_FIELDS for value in fields[key]))
        codes = (raw_codes | typed_codes) & self.index.keys()
        if not (raw_codes & typed_codes & codes) or any(HOST.search(value) for value in article):
            return None
        disclosed = set().union(*(traits(value) for key in MATERIAL_FIELDS for value in fields[key]))
        disclosed.update(set().union(*(traits(value) & FINISHES for key in FINISH_FIELDS for value in fields[key])))
        material, finish, grade = disclosed & MATERIALS, disclosed & FINISHES, disclosed - MATERIALS - FINISHES
        if len(material) > 1 or not material and not finish:
            return None
        if len(finish - {"zinc"}) > 1:
            return None
        color = set()
        if "zinc" in finish:
            color = set().union(*(types(value, ZINC_COLORS)
                                  for key in COLOR_FIELDS | FINISH_FIELDS | MATERIAL_FIELDS for value in fields[key]))
            if len(color) > 1:
                return None
        drive = set().union(*(types(value, DRIVE_PATTERNS) for key in DRIVE_FIELDS for value in fields[key]))
        head = set().union(*(types(value, HEAD_PATTERNS) for key in HEAD_FIELDS | FINISH_FIELDS
                             for value in fields[key]))
        if len(drive) > 1 or len(head) > 1:
            return None
        evidence_roles = set().union(*(role_terms(value) for value in article),
                                     *(role_terms(value) for key in ROLE_FIELDS for value in fields[key]))
        matches, specific_color, plain_steel = set(), set(), set()
        for candidate in set().union(*(self.index[code] for code in codes)):
            same_scheme = {code for code in codes if code[0] in {part[0] for part in candidate.codes}}
            if candidate.codes != same_scheme or not candidate.codes & typed_codes & raw_codes:
                continue
            if (not candidate.material <= material or not candidate.grade <= grade
                    or drive and drive != candidate.drive
                    or head and candidate.head and candidate.head.isdisjoint(head)
                    or not overlaps_role(evidence_roles, candidate.role_words)):
                continue
            if (finish == {"plain"} and material == candidate.material == {"steel"} and not candidate.finish):
                plain_steel.add(candidate.path)
            if candidate.finish == finish and candidate.color <= color:
                (specific_color if candidate.color else matches).add(candidate.path)
        selected = specific_color or matches or plain_steel
        return next(iter(selected)) if len(selected) == 1 else None
