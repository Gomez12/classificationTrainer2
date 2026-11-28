"""Recognize product and assortment fields embedded in a single description."""

from collections import defaultdict
import re

from .catalog_evidence import literal
from .supplied_fields import ROLE_PREFIXES


INLINE_FEATURES = (
    "inline_path_agrees",
    "inline_path_conflicts",
    "inline_order_unspecified",
    "sparse_product_text",
)

FIELD_BOUNDARIES = {
    "articlename", "name", "naam", "brand", "merk", "marque", "marke", "type", "kind",
    "groep", "gamme", "range", "produktreihe", "toepassing", "application", "verwendung",
    "variant a", "variant b", "colour", "color", "farbe", "supplier group", "model",
}
UNSELECTED = re.compile(
    r"(?:selected variant is missing|version choisie n['’]est pas indiquée|gekozen uitvoering staat er niet bij|"
    r"gewählte ausführung fehlt|ordered variant is missing|variante commandée est inconnue|"
    r"welke uitvoering is besteld|bestellte ausführung ist unbekannt)", re.I,
)


def split_fields(text, pattern):
    markers = list(pattern.finditer(text))
    fields = {}
    for index, marker in enumerate(markers):
        end = markers[index + 1].start() if index + 1 < len(markers) else len(text)
        key = literal(marker.group("field"))
        value = text[marker.end():end].strip()
        if value:
            fields.setdefault(key, []).append(value)
    return text[:markers[0].start()] if markers else text, fields


class InlineConfidenceContext:
    def __init__(self, catalog, terms, agreement):
        self.catalog, self.terms, self.agreement = catalog, terms, agreement
        self.parent_items = defaultdict(list)
        for leaf in catalog.leaves:
            self.parent_items[leaf.rpartition("/")[0]].append(leaf)
        fields = agreement.order_fields | agreement.assortment_fields | FIELD_BOUNDARIES
        names = "|".join(re.escape(name) for name in sorted(fields, key=lambda name: (-len(name), name)))
        self.field_pattern = re.compile(rf"(?<!\S)(?P<field>{names}):\s+", re.I)
        reference_prefixes = ("Ter referentie, niet meegeleverd", "À titre de référence, non fourni",
                              "Nur als Referenz, nicht im Lieferumfang", *(reference for reference, _ in ROLE_PREFIXES))
        phrases = "|".join(re.escape(reference) for reference in reference_prefixes)
        self.reference_pattern = re.compile(rf"(?:{phrases}):[^.?!]*(?:[.?!]|$)", re.I)

    def candidates(self, text, parents):
        evidence = " " + " ".join(self.terms(self.reference_pattern.sub("", text))) + " "
        matched = []
        for parent in parents:
            for leaf in self.parent_items[parent]:
                for label in self.catalog.nodes[leaf].values():
                    terms = " ".join(self.terms(label))
                    if terms and f" {terms} " in evidence:
                        matched.append((len(terms.split()), len(terms), leaf))
        if not matched:
            return set()
        best = max((length, size) for length, size, _ in matched)
        return {leaf for length, size, leaf in matched if (length, size) == best}

    def measure(self, canonical, leaf, product_words):
        segments = [segment.partition(": ") for segment in canonical.split(" | ")]
        text = [value for key, _, value in segments if key in self.agreement.descriptions]
        has_named_title = any(key in self.agreement.names for key, _, _ in segments)
        sparse = float(len(product_words) <= 2)
        if has_named_title or len(text) != 1:
            return 0.0, 0.0, 0.0, sparse
        description = text[0]
        prefix, fields = split_fields(description, self.field_pattern)
        assortments = [value for key, values in fields.items() if key in self.agreement.assortment_fields for value in values]
        parents = {parent for path in assortments
                   for parent in self.agreement.parents.get(literal(path.strip(". ")), ())}
        unselected = (UNSELECTED.search(description) is not None
                      or bool(fields.get("variant a") and fields.get("variant b")))
        order = [value for key, values in fields.items() if key in self.agreement.order_fields for value in values]
        typed = [self.candidates(item, parents) for item in order] if parents else []
        detectable = [matches for matches in typed if matches]
        if len(detectable) > 1 and not set.intersection(*detectable):
            return 0.0, 1.0, 1.0, sparse
        targets = set.intersection(*detectable) if detectable else self.candidates(prefix, parents)
        if unselected or len(targets) != 1:
            return 0.0, 0.0, float(unselected or len(targets) > 1), sparse
        return float(leaf in targets), float(leaf not in targets), 0.0, sparse
