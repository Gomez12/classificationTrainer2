"""Recover catalog-recognized Dutch compound heads in supplier article fields."""

from functools import lru_cache
import re

from product_names import DESCRIPTION_FIELDS, TITLE_FIELDS
from role_retrieval import words
from tabular_article_focus import article_focus, is_tabular_article
from xml_context_search import XMLContextSearch


COMPOUND_MODES = {"dutch_compound_expansion", "dutch_compound_reserve"}
LINKERS = ("en", "e", "s")
DIMINUTIVE = re.compile(r"([a-z]{6,})(?:je|tje)\Z")


class DutchCatalogCompounds:
    def __init__(self, catalog):
        self.vocabulary = {word for labels in catalog.nodes.values()
                           for word in words(labels.get("nl-NL", "")) if word.isalpha() and len(word) >= 3}
        self.leaf_heads = {}
        self.heads = set()
        self.diminutives = {}
        for leaf in catalog.leaves:
            label = catalog.nodes[leaf].get("nl-NL", "").partition(",")[0]
            found = [word for word in words(label) if word.isalpha() and len(word) >= 4]
            if not found:
                continue
            head = found[0]
            self.leaf_heads[leaf] = head
            self.heads.add(head)
            if matched := DIMINUTIVE.fullmatch(head):
                base = matched[1]
                self.diminutives.setdefault(base, set()).add(head)

    @lru_cache(maxsize=4096)
    def parts(self, token):
        if token in self.vocabulary or len(token) < 8 or not token.isalpha():
            return ()
        if len(values := self.diminutives.get(token, ())) == 1:
            return tuple(values)
        for split in range(3, len(token) - 3):
            prefix, suffix = token[:split], token[split:]
            if suffix not in self.heads:
                continue
            if prefix in self.vocabulary:
                return prefix, suffix
            for ending in LINKERS:
                if prefix.endswith(ending) and prefix[:-len(ending)] in self.vocabulary:
                    return prefix[:-len(ending)], suffix
        return ()

    def evidence_words(self, product):
        recovered = {}
        for segment in product.evidence.split(" | "):
            field, separator, value = segment.partition(": ")
            if separator and field.casefold().strip() in TITLE_FIELDS | DESCRIPTION_FIELDS:
                for token in words(value[:280]):
                    if parts := self.parts(token):
                        recovered[token] = parts
        return recovered if 0 < len(recovered) <= 4 else {}


class DutchCompoundSearch(XMLContextSearch):
    def __init__(self, catalog, lexical, mode):
        super().__init__(lexical, "xml_rank_article_fields")
        self.lexical = lexical
        self.index = DutchCatalogCompounds(catalog)
        self.reserve = mode == "dutch_compound_reserve"

    @lru_cache(maxsize=512)
    def views(self, product):
        baseline = super().retrieve_product(product, 48)
        if not is_tabular_article(product) or product.language.split("-", 1)[0] not in {"nl", "und"}:
            return baseline, (), None
        parts = self.index.evidence_words(product)
        if not parts:
            return baseline, (), None
        suffixes = {found[-1] for found in parts.values()}
        extension = " ".join(dict.fromkeys(word for found in parts.values() for word in found))
        expanded = self.lexical.retrieve(f"Article role: {extension} | {product.evidence}", 48, product.language)
        article = article_focus(product.evidence)
        if not article or not self.reserve:
            return baseline, expanded, None
        alternate = self.lexical.retrieve(f"{extension} | {article}", 36, product.language)
        proposal = next((leaf for leaf, _ in alternate if self.index.leaf_heads.get(leaf) in suffixes), None)
        return baseline, expanded, proposal

    def retrieve_product(self, product, limit):
        baseline, expanded, proposal = self.views(product)
        if not self.reserve:
            return (expanded or baseline)[:limit]
        if not proposal or len(baseline) < 8 or proposal in dict(baseline[:8]):
            return baseline[:limit]
        ordered = [leaf for leaf, _ in baseline if leaf != proposal]
        ordered.insert(7, proposal)
        return [(leaf, score) for leaf, (_, score) in zip(ordered, baseline)][:limit]
