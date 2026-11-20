"""Recognize an article language using unambiguous, reusable catalog words."""

from collections import Counter, defaultdict
from dataclasses import replace
import re
from unicodedata import normalize

from product_names import DESCRIPTION_FIELDS, TITLE_FIELDS


def article_language_text(evidence):
    values = []
    for part in evidence.split(" | "):
        field, separator, value = part.partition(": ")
        if not separator or field.casefold().strip() in TITLE_FIELDS | DESCRIPTION_FIELDS:
            values.append(value if separator else part)
    return " ".join(dict.fromkeys(values))


def vocabulary(text):
    return {word for word in re.findall(r"[^\W\d_]+", normalize("NFC", text).casefold()) if len(word) >= 4}


class CatalogLanguage:
    def __init__(self, catalog):
        observed = defaultdict(lambda: defaultdict(set))
        for path in catalog.leaves:
            family = path.rsplit("/", 1)[0]
            for locale, description in catalog.nodes[path].items():
                language = locale.split("-", 1)[0]
                for word in vocabulary(description):
                    observed[word][language].add(family)
        self.words = {}
        for word, languages in observed.items():
            if len(languages) == 1:
                (language, families), = languages.items()
                if len(families) >= 2:
                    self.words[word] = language

    def assign(self, product):
        if product.language != "und":
            return product
        votes = Counter(self.words[word] for word in vocabulary(article_language_text(product.evidence))
                        if word in self.words)
        ranked = votes.most_common(2)
        if not ranked:
            return product
        language, count = ranked[0]
        runner_up = ranked[1][1] if len(ranked) == 2 else 0
        if count < 2 or count <= 2 * runner_up:
            return product
        return replace(product, language=language)
