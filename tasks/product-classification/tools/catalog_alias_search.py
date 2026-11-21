"""Offer catalog candidates from versioned multilingual product-role aliases."""

from collections import defaultdict
from functools import lru_cache
from pathlib import Path

from machine_function_search import MachineFunctionSearch
from product_names import named_fields
from role_retrieval import words


ALIAS_SEARCH_MODES = {"localized_alias_lead", "localized_alias_reserve"}
RESOURCE = Path(__file__).resolve().parents[1] / "experiments/candidates/catalog-aliases/multilingual-role-aliases-v1.tsv"


class CatalogAliasSearch(MachineFunctionSearch):
    def __init__(self, catalog, lexical, mode):
        super().__init__(catalog, lexical)
        self.mode = mode
        self.catalog = catalog
        self.aliases = defaultdict(dict)
        for line in RESOURCE.read_text(encoding="utf-8").splitlines():
            language, form, canonical = line.split("\t")
            tokens, normalized = tuple(words(form)), tuple(words(canonical))
            if not tokens or not normalized or tokens in self.aliases[language]:
                raise ValueError("Localized aliases must have unique nonempty product terms")
            self.aliases[language][tokens] = normalized

    @lru_cache(maxsize=1024)
    def substitute(self, evidence, language):
        names, descriptions = named_fields(evidence)
        if len(names) != 1 or not descriptions:
            return None
        primary = tuple(words(next(iter(names))))[:24]
        secondary = [tuple(words(value))[:24] for value in descriptions]
        available = defaultdict(set)
        for tag, table in self.aliases.items():
            for key, replacement in table.items():
                size = len(key)
                applicable = any(primary[index:index + size] == key for index in range(len(primary)))
                if not applicable:
                    applicable = any(line[index:index + size] == key
                                     for line in secondary for index in range(min(5, len(line))))
                if applicable:
                    available[(tag == language, size)].add((tag, replacement))
        if not available:
            return None
        choices = available[max(available)]
        if len(choices) != 1:
            return None
        tag, phrase = next(iter(choices))
        evidence = tuple(dict.fromkeys([*phrase, *primary[:16]]))
        return tag, phrase, " ".join(evidence)

    def retrieve_product(self, product, limit):
        reference = super().retrieve_product(product, limit)
        if len(reference) != limit or limit < 8 or self.query(product) or self.supported_leaf(product):
            return reference
        if not (query := self.substitute(product.evidence, product.language.split("-", 1)[0])):
            return reference
        tag, phrase, evidence = query
        locale = "nl-NL" if tag == "nl" else tag
        if any(tuple(words(self.catalog.nodes[leaf].get(locale, ""))) == phrase for leaf, _ in reference):
            return reference
        proposals = self.lexical.retrieve(evidence, 4, tag)
        known = {leaf for leaf, _ in reference}
        options = [leaf for leaf, _ in proposals if leaf not in known][:2]
        if not options:
            return reference
        if self.mode == "localized_alias_lead":
            index = min(2, limit - len(options))
            ordered = [leaf for leaf, _ in reference[:index]] + options
            ordered += [leaf for leaf, _ in reference[index:limit - len(options)]]
            return [(leaf, score) for leaf, (_, score) in zip(ordered, reference, strict=True)]
        return reference[:-len(options)] + [(leaf, score) for leaf, (_, score) in
                                             zip(options, reference[-len(options):], strict=True)]
