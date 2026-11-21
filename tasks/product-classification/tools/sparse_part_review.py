"""Withhold exact labels on generic part descriptions with no application evidence."""

from collections import defaultdict
import re

from product_names import DESCRIPTION_FIELDS, TITLE_FIELDS, normalized_name
from role_retrieval import words


PART_CODE = re.compile(r"(?=.{3,80}\Z)[a-z0-9]+(?:[-/][a-z0-9]+){0,2}\Z", re.I)
GENERIC_HEAD = re.compile(r"([^\W\d_]{2,})(?:\s+\d+(?:[,.]\d+)?\s*(?:mm|cm|v|w)?)?\Z", re.I)
FIELD_ROLES = {**dict.fromkeys(TITLE_FIELDS, "title"), **dict.fromkeys(DESCRIPTION_FIELDS, "description"),
               "brand": "brand", "merk": "brand", "type": "code"}


class SparsePartReview:
    def __init__(self, catalog):
        families = defaultdict(set)
        for leaf in catalog.leaves:
            family = leaf.rsplit("/", 1)[0]
            for tag, label in catalog.nodes[leaf].items():
                locale = tag.split("-", 1)[0]
                for token in words(label):
                    families[locale, token].add(family)
        self.ambiguous = {key for key, options in families.items() if len(options) >= 2}

    def choose(self, product):
        if product.reason:
            return None
        fields = {}
        for part in product.evidence.split(" | "):
            name, separator, value = part.partition(": ")
            role = FIELD_ROLES.get(normalized_name(name))
            if not separator or not role or role in fields or not value.strip():
                return None
            fields[role] = normalized_name(value)
        if fields.keys() != {"title", "description", "brand", "code"} or fields["title"] != fields["description"]:
            return None
        code = fields["code"]
        if not PART_CODE.fullmatch(code) or not any(character.isdecimal() for character in code):
            return None
        name = GENERIC_HEAD.fullmatch(fields["title"])
        if not name:
            return None
        token = next(iter(words(name[1])), "")
        locale = product.language.split("-", 1)[0]
        if (locale, token) in self.ambiguous:
            return "insufficient_information"
        return None
