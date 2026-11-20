"""Recover a catalog phrase corroborated by the article and an XML introduction."""

from collections import defaultdict
from functools import lru_cache
import re
from unicodedata import normalize

from catalog_language import article_language_text
from xml_context_evidence import NUMBERED_SPECIFICATION, has_distinct_xml_article
from xml_context_search import XMLContextSearch


XML_INTRO_MODES = {"xml_intro_phrase_reserve": 7, "xml_intro_phrase_rank4": 3}
STOP = set("avec dans des pour sans sur une produit article this that with from ohne eine für "
           "mit aus het een voor met zonder gebruikt länge types type".split())
REFERENCE_START = re.compile(r"^(?:compatible|compatibel|passend|geeignet|suitable|geschikt|voor|pour|für|for)\b")


def tokens(text):
    return tuple(re.findall(r"[^\W_]+", normalize("NFC", text).casefold()))


def content_terms(words):
    return {word.removesuffix("s") for word in words
            if len(word) >= 3 and word.isalpha() and word not in STOP}


class XMLIntroPhraseSearch(XMLContextSearch):
    def __init__(self, catalog, lexical, mode):
        if mode not in XML_INTRO_MODES:
            raise ValueError(f"Unknown XML introduction policy: {mode}")
        super().__init__(lexical, "xml_rank_article_fields")
        self.slot = XML_INTRO_MODES[mode]
        options = defaultdict(set)
        for leaf in catalog.leaves:
            for language, label in catalog.nodes[leaf].items():
                phrase = tokens(label)
                if 2 <= len(phrase) <= 8:
                    options[language.split("-", 1)[0], phrase].add(leaf)
        self.unique = {key: next(iter(leaves)) for key, leaves in options.items() if len(leaves) == 1}

    @lru_cache(maxsize=512)
    def nominee(self, product):
        locale = product.language.split("-", 1)[0]
        if locale == "und" or not has_distinct_xml_article(product):
            return None
        article_terms = content_terms(tokens(article_language_text(product.evidence)))
        proposed = set()
        for entry in product.evidence.split(" | "):
            name, separator, value = entry.partition(": ")
            if not separator or not NUMBERED_SPECIFICATION.fullmatch(name.strip().casefold()):
                continue
            lead = re.split(r"[.!?](?=\s|$)", value.lstrip(), maxsplit=1)[0].strip().casefold()
            if REFERENCE_START.match(lead):
                continue
            words = tokens(lead)[:22]
            if len(article_terms & content_terms(words)) < 2:
                continue
            for index in range(min(4, len(words))):
                for length in range(min(len(words) - index, 8), 1, -1):
                    phrase = words[index:index + length]
                    if (leaf := self.unique.get((locale, phrase))) and content_terms(phrase) & article_terms:
                        proposed.add(leaf)
                        break
        return next(iter(proposed)) if len(proposed) == 1 else None

    @lru_cache(maxsize=512)
    def baseline_ranking(self, product, limit):
        return super().retrieve_product(product, limit)

    def retrieve_product(self, product, limit):
        ranked = self.baseline_ranking(product, max(48, limit))
        if not ranked or not (leaf := self.nominee(product)):
            return ranked[:limit]
        if self.slot >= len(ranked) or any(path == leaf for path, _ in ranked[:self.slot + 1]):
            return ranked[:limit]
        ordered = [path for path, _ in ranked if path != leaf]
        ordered.insert(self.slot, leaf)
        return [(path, score) for path, (_, score) in zip(ordered, ranked)][:limit]
