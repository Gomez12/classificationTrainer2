"""Recognize a compatibility reference when the actual delivery is unspecified."""

from explicit_review import MISSING_RE, pattern
from product_names import DESCRIPTION_FIELDS


COMPATIBILITY_FIELDS = {
    "compatibility", "compatibility reference", "compatibiliteit", "compatibilité",
    "kompatibilität", "kompatibilitätsangabe",
}
SUPPLIED_UNSPECIFIED = pattern((
    r"\b(?:item|product|part|article) (?:supplied|delivered|ordered) (?:is|remains) unspecified\b",
    r"\b(?:supplied|delivered|ordered) (?:item|product|part|article) (?:is|remains) unspecified\b",
))
REFERENCE_ONLY = pattern((
    r"\b(?:only|solely)\b.{0,30}\bcompatib(?:le|ility)\b",
    r"\b(?:alleen|uitsluitend)\b.{0,30}\bcompatib(?:el|iliteit)\b",
    r"\b(?:uniquement|seulement)\b.{0,30}\bcompatib(?:le|ilité)\b",
    r"\b(?:nur|ausschließlich)\b.{0,30}\b(?:kompatibel|kompatibilitätsangabe|kompatibilität)\b",
))


class ExplicitCompatibilityReview:
    def choose(self, product):
        if product.reason:
            return None
        fields = {"description": [], "compatibility": []}
        for part in product.evidence.split(" | "):
            key, separator, value = part.partition(": ")
            if not separator or not value.strip():
                continue
            key = key.strip().casefold()
            if key in DESCRIPTION_FIELDS:
                fields["description"].append(value[:400])
            elif key in COMPATIBILITY_FIELDS:
                fields["compatibility"].append(value)
        description = " ".join(fields["description"])
        if (fields["compatibility"] and REFERENCE_ONLY.search(description)
                and (MISSING_RE.search(description) or SUPPLIED_UNSPECIFIED.search(description))):
            return "insufficient_information"
        return None
