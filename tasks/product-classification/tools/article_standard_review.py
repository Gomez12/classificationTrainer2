"""Review conflicting article standards from independent XML fields."""

import re

from product_names import DESCRIPTION_FIELDS
from technical_retrieval import NEGATED, STANDARD


DIN_ISO = re.compile(r"\bDIN\s+ISO\s+([0-9]{2,6})\b(?![-/][0-9])", re.IGNORECASE)
NUMBER = re.compile(r"[0-9]{2,6}\Z")
NORM_LABEL = re.compile(r"din\s*/\s*iso\Z")
ALTERNATIVE = re.compile(r"\b(?:of|ou|oder|or|compatible|kompatibel|compatibel)\b", re.IGNORECASE)


class ArticleStandardReview:
    def choose(self, product):
        if product.reason or not product.source.rsplit("!", 1)[-1].casefold().endswith(".xml"):
            return None
        descriptions, standards = [], []
        for part in product.evidence.split(" | "):
            key, separator, value = part.partition(": ")
            if not separator:
                continue
            name = key.strip().casefold()
            if name in DESCRIPTION_FIELDS:
                descriptions.append(value.strip())
            elif NORM_LABEL.fullmatch(name):
                standards.append(value.strip())
        if len(descriptions) != 1 or len(standards) != 1:
            return None
        description, typed = descriptions[0], standards[0]
        mentioned = list(STANDARD.finditer(description))
        declared = DIN_ISO.search(description)
        if (len(mentioned) != 1 or not declared or not NUMBER.fullmatch(typed)
                or ALTERNATIVE.search(description) or NEGATED.search(description[:declared.start()])):
            return None
        return "ambiguous_product" if int(declared[1]) != int(typed) else None
