"""Reserve one catalog option for a complete French article phrase."""

from collections import defaultdict
from functools import lru_cache
import re
from unicodedata import normalize

from product_names import DESCRIPTION_FIELDS, TITLE_FIELDS
from xml_context_evidence import has_distinct_xml_article
from xml_context_search import XMLContextSearch


FRENCH_PHRASE_MODES = {"xml_french_article_phrase", "xml_french_confirmed_phrase"}
WORD = re.compile(r"[^\W\d_]+|\d+")
FUNCTION_WORDS = {"a", "à", "d", "de", "des", "du", "en", "et", "l", "la", "le", "les", "pour", "sans"}
REFERENCE_TERMS = {"adaptable", "compatible", "pour"}


def french_words(text):
    words = WORD.findall(normalize("NFC", text).casefold())
    return tuple(word[:-1] if len(word) >= 5 and
                 (word.endswith("s") or word.endswith(("eaux", "eux"))) else word
                 for word in words)


class FrenchPhraseIndex:
    def __init__(self, catalog):
        options = defaultdict(set)
        for leaf in catalog.leaves:
            for locale, label in catalog.nodes[leaf].items():
                if locale.split("-", 1)[0] != "fr":
                    continue
                phrase = french_words(label)
                if 2 <= len(phrase) <= 8 and len(set(phrase) - FUNCTION_WORDS) >= 2:
                    options[phrase].add(leaf)
        self.options = {phrase: next(iter(leaves)) for phrase, leaves in options.items() if len(leaves) == 1}

    def leading_matches(self, field):
        first = re.split(r"[.!?;](?=\s|$)", field[:200], maxsplit=1)[0]
        words = french_words(first)[:16]
        matches = set()
        for start in range(min(4, len(words))):
            if words[start] in REFERENCE_TERMS or (start and words[start - 1] in REFERENCE_TERMS):
                break
            for size in range(min(8, len(words) - start), 1, -1):
                if leaf := self.options.get(words[start:start + size]):
                    matches.add(leaf)
                    break
        return matches

    @lru_cache(maxsize=512)
    def article_matches(self, product):
        if product.language.casefold().split("-", 1)[0] != "fr" or not has_distinct_xml_article(product):
            return set(), set()
        descriptions, titles = set(), set()
        for piece in product.evidence.split(" | "):
            field, separator, value = piece.partition(": ")
            field = field.casefold().strip()
            if separator and field in DESCRIPTION_FIELDS:
                descriptions.add(value)
            elif separator and field in TITLE_FIELDS:
                titles.add(value)
        article = set().union(*(self.leading_matches(value) for value in descriptions))
        corroborating = set().union(*(self.leading_matches(value) for value in titles - descriptions))
        return article, corroborating


class FrenchPhraseSearch(XMLContextSearch):
    def __init__(self, catalog, lexical, mode):
        super().__init__(lexical, "xml_rank_article_fields")
        self.index = FrenchPhraseIndex(catalog)
        self.require_confirmation = mode == "xml_french_confirmed_phrase"

    @lru_cache(maxsize=512)
    def baseline_ranking(self, product):
        return super().retrieve_product(product, 48)

    def retrieve_product(self, product, limit):
        ranked = self.baseline_ranking(product)
        article, corroborating = self.index.article_matches(product)
        leaves = article & corroborating if self.require_confirmation else article
        if len(leaves) != 1 or len(ranked) < 8:
            return ranked[:limit]
        leaf = next(iter(leaves))
        if any(path == leaf for path, _ in ranked[:8]):
            return ranked[:limit]
        ordered = [path for path, _ in ranked if path != leaf]
        ordered.insert(7, leaf)
        return [(path, score) for path, (_, score) in zip(ordered, ranked)][:limit]
