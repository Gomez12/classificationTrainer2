"""Measure semantic choices without separately identified supplier context."""

import json

from article_field_retrieval import SERIES_FIELDS, series_scope
from catalog_retrieval import REFERENCE_FIELDS


ILLUSTRATED_REFERENCE_FIELDS = {"illustrated reference", "afgebeelde referentie", "référence illustrée",
                                "abgebildete referenz"}
CONTEXT_FIELDS = SERIES_FIELDS | REFERENCE_FIELDS | ILLUSTRATED_REFERENCE_FIELDS


def article_only(evidence):
    return " | ".join(segment for segment in evidence.split(" | ")
                      if segment.partition(": ")[0].strip().casefold() not in CONTEXT_FIELDS)


class ArticleContextOptions:
    """Use the original instructions and ordered choices for the focused model call."""

    def __init__(self, model):
        self.model = model
        self.applied = False

    def choose(self, conversation, count):
        data = json.loads(conversation[-1]["content"])
        if not isinstance(data["product"], str) or len(data["options"]) != count:
            raise ValueError("Expected the original normalized product and candidate options")
        evidence = data["product"]
        self.applied = series_scope(evidence)["series_and_variant_evidence"]
        if not self.applied:
            return self.model.choose(conversation, count)
        data["product"] = article_only(evidence)
        content = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
        content = content.replace("<", "\\u003c").replace(">", "\\u003e")
        return self.model.choose([*conversation[:-1], {**conversation[-1], "content": content}], count)
