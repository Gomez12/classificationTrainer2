"""Detect a narrow conflict between the sold article and its standard-bearing title."""

import re

from direct_title import UNCERTAIN, begins_with_name, words
from product_names import named_fields
from standard_evidence import StandardEvidence, qualifiers
from technical_retrieval import standard_keys


MATERIALS = {"steel", "stainless", "aluminium", "brass", "copper"}
ALTERNATIVES = re.compile(r"\b(?:or|of|ou|oder)\b")


class StandardConflictEvidence(StandardEvidence):
    def choose(self, product):
        if product.reason:
            return False
        titles, descriptions = named_fields(product.evidence)
        if len(titles) != 1 or len(descriptions) != 1:
            return False
        title, description = next(iter(titles)), next(iter(descriptions)).strip("[] ")
        paths = self.title_paths.get(title, ())
        title_keys, article_keys = standard_keys(title), standard_keys(description)
        if len(paths) != 1 or len(title_keys) != 1 or len(article_keys) != 1 or UNCERTAIN.search(description):
            return False
        if not any(begins_with_name(words(description), role) for role in self.roles[next(iter(paths))]):
            return False
        title_scheme, title_code = next(iter(title_keys))
        article_scheme, article_code = next(iter(article_keys))
        if title_scheme == article_scheme and title_code != article_code:
            return True
        article_materials = MATERIALS & qualifiers(description)
        title_materials = MATERIALS & qualifiers(title)
        return (article_keys == title_keys and bool(title_materials)
                and (len(article_materials) == 1 and article_materials.isdisjoint(title_materials)
                     or len(article_materials) > 1 and ALTERNATIVES.search(description) is not None))
