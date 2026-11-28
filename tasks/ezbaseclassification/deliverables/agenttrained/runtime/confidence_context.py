"""Measure catalog context and sold-item corroboration for confidence only."""

from math import log1p
import re

from .catalog_evidence import CaptionAgreement, literal
from .confidence_inline import InlineConfidenceContext


CONTEXT_FEATURES = (
    "evidence_word_count",
    "catalog_caption_aliases",
    "parent_context_match",
    "explicit_supply_match",
    "typed_path_agreement",
    "typed_field_conflict",
)

SUPPLIED_FIELDS = {
    "geleverd artikel", "besteld artikel", "delivered item", "supplied item", "ordered item",
    "article fourni", "article livré", "article commandé",
    "lieferposition", "gelieferter artikel", "bestellter artikel",
}


def canonical_fields(evidence):
    fields = []
    for segment in evidence.split(" | "):
        key, separator, value = segment.partition(": ")
        if separator:
            fields.append(f"{literal(key).removeprefix('product property ')}: {value}")
        else:
            fields.append(segment)
    return " | ".join(fields)


def contains_caption(text, caption):
    return bool(caption and f" {caption} " in text)


class ConfidenceContext:
    def __init__(self, catalog, terms, titles, descriptions, *, include_inline=False):
        self.catalog = catalog
        self.terms = terms
        self.agreement = CaptionAgreement(catalog, titles, descriptions)
        self.agreement.order_fields.update(SUPPLIED_FIELDS)
        self.inline = InlineConfidenceContext(catalog, terms, self.agreement) if include_inline else None
        options = "|".join(re.escape(key) for key in sorted(self.agreement.order_fields))
        self.order_pattern = re.compile(rf"(?:^|[.!?]\s+)(?:{options}):\s+(.+?)(?=[.!?](?:\s|$)|$)", re.I)

    def measure(self, evidence, leaf):
        canonical = canonical_fields(evidence)
        description_words = set()
        supplied = set()
        for field in canonical.split(" | "):
            key, separator, value = field.partition(": ")
            if not separator or key in self.agreement.names or key in self.agreement.descriptions:
                description_words.update(self.terms(value if separator else field))
            if key in self.agreement.order_fields:
                supplied.add(value)
            elif key in self.agreement.descriptions:
                supplied.update(match.group(1) for match in self.order_pattern.finditer(value))
        text = " " + " ".join(self.terms(canonical)) + " "
        detected, aliases, parent_match = [], [], []
        for tag, label in self.catalog.nodes[leaf].items():
            native_caption = " ".join(self.terms(label))
            if contains_caption(text, native_caption):
                detected.append(native_caption)
                aliases.append(len(self.agreement.items[literal(label)]))
            ancestry = self.catalog.labels(leaf, tag)[:-1]
            parent_labels = {" ".join(self.terms(value)) for value in ancestry if value}
            parent_labels.discard(native_caption)
            parent_match.append(sum(contains_caption(text, caption) for caption in parent_labels) / 3)
        match = self.agreement.inspect(canonical)
        corroborated = match.corroborated
        agrees = 0.0 if corroborated is None else (1.0 if corroborated == leaf else -1.0)
        contradictions = {
            "conflicting fields", "title and ordered variant disagree", "item and assortment disagree",
            "translations disagree",
        }
        caption_terms = set(" ".join(detected).split())
        supply_match = any(contains_caption(f" {' '.join(self.terms(value))} ", caption)
                           for value in supplied for caption in detected)
        contextual = (
            log1p(len(description_words - caption_terms)),
            log1p(max(0, max(aliases, default=1) - 1)),
            max(parent_match, default=0.0),
            float(supply_match),
            agrees,
            float(match.reason in contradictions),
        )
        return contextual if self.inline is None else contextual + self.inline.measure(canonical, leaf, description_words)
