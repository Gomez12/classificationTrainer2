"""Check whether a generic spare-part name is supported solely by compatibility."""

import re

from product_names import normalized_name
from role_retrieval import words
from sparse_part_review import FIELD_ROLES, GENERIC_HEAD, SparsePartReview


ROLES = {
    **FIELD_ROLES, "kind": "group", "fits on model": "fit", "passend op model": "fit",
    "passend für modell": "fit", "modèle compatible": "fit",
}
PARTS = re.compile(r"\b(?:parts|onderdelen|ersatzteile|pièces détachées)\b", re.IGNORECASE)


class CompatibilityOnlyReview(SparsePartReview):
    def choose(self, product):
        if product.reason:
            return None
        fields = {}
        for part in product.evidence.split(" | "):
            name, separator, value = part.partition(": ")
            role = ROLES.get(normalized_name(name))
            if not separator or role is None or role in fields or not value.strip():
                return None
            fields[role] = normalized_name(value)
        if not {"title", "group", "fit"} <= fields.keys() or not PARTS.search(fields["group"]):
            return None
        if fields.get("description", fields["title"]) != fields["title"]:
            return None
        name = GENERIC_HEAD.fullmatch(fields["title"])
        if not name:
            return None
        word = next(iter(words(name[1])), "")
        if (product.language.split("-", 1)[0], word) in self.ambiguous:
            return "insufficient_information"
        return None
