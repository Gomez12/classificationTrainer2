"""Validate a structured catalog variant against independent sold-article evidence."""

from collections import defaultdict
import re
from unicodedata import normalize

from explicit_review import ExplicitReview
from product_names import DESCRIPTION_FIELDS, TITLE_FIELDS
from role_retrieval import words
from standard_evidence import qualifiers


VARIANT_FIELDS = {"variant", "variante", "uitvoering", "ausführung", "exécution", "version", "variant designation", "surface",
                  "surface finish", "protection de surface", "afwerking", "finition", "oberfläche", "materiaal",
                  "material", "matériau", "matériel", "matériau/qualité", "matière", "werkstoff"}
CONTEXT_WARNING = re.compile(
    r"\b(?:compatible\w*|compatibel\w*|ersatzteil|losse onderdeel|refit|fits only|pièce de rechange|"
    r"repair kit|réparation|version provisoire|deux variantes|deux versions|two revisions|compare|vergleichstabelle|"
    r"illustrat\w*|pictured|photograph\w*|shown for reference|photo|abgebildet|"
    r"unknown|unbekannt|onbekend|indéterminé\w*|unspecified|nicht identifiziert|reste à confirmer)\b", re.I,
)
PLAIN_VARIANTS = {"plain", "standard", "basic", "normal", "universal", "divers", "overig", "geen", "unknown"}
MULTILINGUAL_EQUIVALENTS = (
    (r"\b(?:stainless(?: steel)?|roestvast staal|inox(?:ydable)?|edelstahl|rostfreier stahl|rvs)\b", " inox "),
    (r"\b(?:aluminium|aluminum|alu)\b", " aluminium "),
    (r"\b(?:galvani[sz]é(?:e)?|galvani[sz]ed|verzinkt|verzinkte[snr]?|zinc coated|zingu(?:é|ée)|met zinklaag)\b", " galvanized "),
    (r"\b(?:brass|messing|laiton)\b", " brass "),
    (r"\b(?:acier|steel|staal|stahl)\b", " steel "),
    (r"\b(?:copper|koper|kupfer|cuivre)\b", " copper "),
    (r"\b(?:kunststof|plastic|kunststoff|plastique)\b", " plastic "),
    (r"\b(?:n[eé]odyme|n[eé]odymium|neodym)\b", " neodymium "),
)


def variant_signature(label):
    normalized = label.casefold()
    for expression, replacement in MULTILINGUAL_EQUIVALENTS:
        normalized = re.sub(expression, replacement, normalized)
    decomposed = normalize("NFKD", normalized)
    plain = "".join(char for char in decomposed if not 0x300 <= ord(char) <= 0x36f)
    tokens = tuple(re.findall(r"[^\W_]+", plain))
    if tokens and not set(tokens) <= PLAIN_VARIANTS:
        return tokens
    return None


def normalized_fields(evidence):
    titles, descriptions, properties = set(), [], defaultdict(set)
    for entry in evidence.split(" | "):
        key, marker, value = entry.partition(": ")
        if not marker:
            continue
        label = key.casefold()
        if label in TITLE_FIELDS:
            titles.add(value)
        elif label in DESCRIPTION_FIELDS:
            descriptions.append(value)
        elif label in VARIANT_FIELDS and (signature := variant_signature(value)) is not None:
            properties[label].add(signature)
    return titles, descriptions, properties


class DeclaredVariant:
    def __init__(self, catalog):
        self.roles = defaultdict(lambda: defaultdict(set))
        signatures = defaultdict(set)
        self.guard = ExplicitReview()
        for leaf in catalog.leaves:
            for label in catalog.nodes[leaf].values():
                role, separator, qualifier = label.partition(",")
                role_tokens = tuple(words(role))
                signature = variant_signature(qualifier)
                if role_tokens and len(role) >= 5:
                    signatures[role_tokens].add(leaf.rsplit("/", 1)[0])
                    if separator and signature:
                        self.roles[role_tokens][signature].add(leaf)
        self.unambiguous_roles = {role for role, families in signatures.items() if len(families) == 1}

    def choose(self, product):
        if product.reason or self.guard.choose(product):
            return None
        titles, descriptions, properties = normalized_fields(product.evidence)
        if len(titles) != 1 or not descriptions or not properties:
            return None
        if any(len(values) != 1 for values in properties.values()) or any(
                CONTEXT_WARNING.search(value) for value in descriptions):
            return None
        title = next(iter(titles))
        head = tuple(words(title))
        if head not in self.unambiguous_roles or CONTEXT_WARNING.search(title):
            return None
        if not all(tuple(words(description)[:len(head)]) == head for description in descriptions):
            return None
        choices = self.roles.get(head, {})
        all_values = {variant for values in properties.values() for variant in values}
        hypothesis = {leaf for variant in all_values for leaf in choices.get(variant, ())}
        if len(hypothesis) != 1:
            return None
        tags = {name for values in properties.values() for value in values for name in qualifiers(" ".join(value))}
        if len(tags & {"stainless", "steel", "brass", "copper", "aluminium"}) > 1:
            return None
        return next(iter(hypothesis))
