"""Cross-check explicit article attributes against compatible catalog variants."""

from collections import defaultdict
from functools import lru_cache
import re

from machine_evidence import POWER_GROUPS, power_sources
from standard_evidence import qualifiers
from structured_standard import FINISH_FIELDS
from typed_machine_tap import THREAD_FIELDS, thread_types
from typed_standard_gate import TRAIT_FIELDS


FIELDS = {
    "material": (TRAIT_FIELDS - {"surface", "surface finish", "finish", "afwerking", "oberfläche",
                                "protection de surface"}) | {"matière première"},
    "finish": FINISH_FIELDS | {"finish", "afwerking", "beschichtung", "surface finish", "oppervlaktebehandeling",
                              "revêtement", "traitement de surface", "oberflächenbehandlung"},
    "power": {"power source", "alimentation", "energiequelle", "stroomvoorziening", "voedingsbron"},
    "thread": THREAD_FIELDS,
}
UNCERTAIN = re.compile(r"\b(?:not|no|geen|niet|ohne|nicht|sans|or|ou|of|oder|compatible|compatibel|kompatibel)\b")
OTHER_MATERIALS = {
    "polyamide": r"\b(?:polyamide?|nylon)\b",
    "polyurethane": r"\b(?:polyurethaan|polyurethane|polyuréthane)\b",
    "rubber": r"\b(?:rubber|gummi|caoutchouc)\b",
    "wood": r"\b(?:hout|holz|wood|bois)\b",
    "cast iron": r"\b(?:gietijzer|cast iron|fonte|gusseisen|gußeisen)\b",
}
FINISHES = {"zinc", "hot zinc", "phosphate", "oxide", "plain"}
METALS = {"steel", "stainless", "brass", "copper", "aluminium"}
POWER_FAMILIES = {label: key for key, label in POWER_GROUPS.items()}
THREAD_CLASSES = {"metrisch fijn": "metrisch", "bsp (gasdraad)": "bsp",
                  "rp (bspp)": "bsp", "bspt (conische gasdraad)": "bsp", "g": "bsp"}


def dimension_values(dimension, value):
    if dimension == "material":
        return (qualifiers(value) & METALS) | {name for name, pattern in OTHER_MATERIALS.items()
                                              if re.search(pattern, value)}
    if dimension == "finish":
        values = qualifiers(value) & FINISHES
        if "hot zinc" in values:
            values.discard("zinc")
        return values
    if dimension == "power":
        return power_sources(value, value)
    return {THREAD_CLASSES.get(item, item) for item in thread_types(value)}


def declared_qualifiers(evidence):
    typed = defaultdict(list)
    for part in evidence.split(" | "):
        key, separator, value = part.partition(": ")
        key, value = key.casefold().strip(), value.casefold().strip()
        if separator and value:
            for dimension, names in FIELDS.items():
                if key in names:
                    typed[dimension].append(value)
    declared = {}
    for dimension, values in typed.items():
        forms = [dimension_values(dimension, value) for value in values if len(value) <= 80
                 and not UNCERTAIN.search(value)]
        if len(forms) == len(values) and forms and len(forms[0]) == 1 and all(form == forms[0] for form in forms):
            declared[dimension], = forms[0]
    return declared


def incompatible(dimension, declared, selected):
    if declared == selected:
        return False
    if dimension == "material" and {declared, selected} <= {"steel", "stainless"}:
        return False
    if dimension == "finish" and {declared, selected} <= {"zinc", "hot zinc"}:
        return False
    return True


class CatalogQualifierGuard:
    def __init__(self, catalog):
        self.catalog = catalog

    @lru_cache(maxsize=2048)
    def profile(self, leaf):
        labels = self.catalog.nodes[leaf]
        supported = {}
        for dimension in ("material", "finish", "thread"):
            dutch = dimension_values(dimension, labels.get("nl-NL", "").casefold())
            english = dimension_values(dimension, labels.get("en", "").casefold())
            if len(dutch) == 1 and dutch == english:
                supported[dimension], = dutch
        path = self.catalog.labels(leaf, "nl-NL")
        if path[0] == "Machines" and (power := POWER_FAMILIES.get(path[1].casefold())):
            supported["power"] = power
        return supported

    def compare(self, evidence, prediction, candidates):
        explicit = declared_qualifiers(evidence)
        if not prediction or not explicit:
            return explicit, {}, None
        proposed = self.profile(prediction)
        conflicts = {dimension: (value, proposed[dimension]) for dimension, value in explicit.items()
                     if dimension in proposed and incompatible(dimension, value, proposed[dimension])}
        if not conflicts:
            return explicit, {}, None
        family = prediction.rsplit("/", 1)[0] + "/"
        alternatives = []
        for leaf in candidates:
            if leaf == prediction or not leaf.startswith(family):
                continue
            profile = self.profile(leaf)
            if not all(profile.get(field) == explicit[field] for field in conflicts):
                continue
            if any(field in profile and incompatible(field, value, profile[field])
                   for field, value in explicit.items()):
                continue
            alternatives.append(leaf)
        return explicit, conflicts, alternatives[0] if len(alternatives) == 1 else None
