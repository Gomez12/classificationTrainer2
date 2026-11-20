"""Retrieve catalog leaves corroborated by the article name and a separate description."""

from collections import defaultdict
from functools import lru_cache
import re

from product_names import DESCRIPTION_FIELDS, TITLE_FIELDS, normalized_name
from role_retrieval import words
from standard_evidence import qualifiers


MATERIAL_FIELDS = {"material", "main material", "materiaal", "hoofdmateriaal", "werkstoff", "matière", "matériau",
                   "finish", "afwerking", "oberfläche", "finition"}
REFERENCE = re.compile(r"\b(?:compatible\w*|compatibel\w*|kompatibel\w*|replacement|ersatzteil|"
                       r"reservedeel|pièce de rechange|non identifié)\b", re.I)
PLASTICS = {"kunststof", "plastic", "kunststoff", "plastique", "nylon", "polyamide", "pvc",
            "polypropyleen", "polypropylene", "polypropylène", "polyethyleen", "polyethylene", "polyéthylène"}
POLYMER = "plastic"


def traits(value):
    value = normalized_name(value)
    tags = qualifiers(value)
    material = words(value)
    if PLASTICS.intersection(material):
        tags.add(POLYMER)
    return tags


def fields(evidence):
    items = [item.partition(": ") for item in evidence.split(" | ")]
    names, descriptions, evidence_traits = set(), [], set()
    for label, separator, value in items:
        if not separator:
            continue
        key = label.casefold()
        if key in TITLE_FIELDS:
            names.add(normalized_name(value))
        elif key in DESCRIPTION_FIELDS or key.startswith("specification "):
            descriptions.append(value[:160])
        elif key in MATERIAL_FIELDS:
            evidence_traits.update(traits(value[:60]))
    return names, descriptions, evidence_traits


class CrossFieldCatalog:
    def __init__(self, catalog, lexical):
        self.lexical = lexical
        self.names = defaultdict(set)
        self.variant_traits = defaultdict(set)
        for leaf in catalog.leaves:
            for label in catalog.nodes[leaf].values():
                base, separator, variant = label.partition(",")
                for phrase in (label, base):
                    key = tuple(words(phrase))
                    if key and (len(key) > 1 or len(key[0]) >= 5):
                        self.names[key].add(leaf)
                if separator:
                    self.variant_traits[leaf].update(traits(variant))

    def matches(self, value, leading):
        tokens = words(value)[:16]
        # Search starts close to the front to accommodate a brand or article number.
        limit = min(4, len(tokens)) if leading else min(1, len(tokens))
        accepted = defaultdict(int)
        for offset in range(limit):
            if len(tokens) - offset < 1:
                continue
            for size in range(min(8, len(tokens) - offset), 0, -1):
                key = tuple(tokens[offset:offset + size])
                if (paths := self.names.get(key, set())) and len(paths) <= 32:
                    strength = 2 * size - offset
                    for path in paths:
                        accepted[path] = max(accepted[path], strength)
                    break
        return accepted

    @lru_cache(maxsize=512)
    def corroborated(self, evidence):
        names, descriptions, evidence_traits = fields(evidence)
        if len(names) != 1 or not descriptions:
            return ()
        name = next(iter(names))
        if REFERENCE.search(name) or any(REFERENCE.search(value) for value in descriptions):
            return ()
        title = self.matches(name, False)
        if not title:
            return ()
        combined = defaultdict(int)
        for description in descriptions:
            for path, score in self.matches(description, True).items():
                if path in title:
                    combined[path] = max(combined[path], score + title[path])
        if not combined or len(combined) > 12:
            return ()
        if evidence_traits:
            variants = {path: strength for path, strength in combined.items()
                        if self.variant_traits[path] and self.variant_traits[path] <= evidence_traits}
            if variants:
                combined = variants
        best = max(combined.values())
        leaders = sorted(path for path, strength in combined.items() if strength == best)
        return tuple(leaders) if len(leaders) <= 2 else ()

    def retrieve(self, evidence, limit, language):
        ranked = self.lexical.retrieve(evidence, limit, language)
        if len(ranked) < limit or limit < 4:
            return ranked
        known = {leaf for leaf, _ in ranked}
        candidates = [path for path in self.corroborated(evidence) if path not in known]
        if not candidates:
            return ranked
        leading = ranked[:-len(candidates)]
        return leading + [(path, score) for path, (_, score) in zip(candidates, ranked[-len(candidates):], strict=True)]
