"""Nominate a catalog option when an article name and declared kind agree."""

from functools import lru_cache

from machine_function_search import MachineFunctionSearch
from product_names import named_fields
from role_retrieval import RoleRetrieval, words


ARTICLE_KIND_MODES = {"article_kind_first": 1, "article_kind_front": 3, "article_kind_extra": 1, "article_kind_identity": 1}
KIND_FIELDS = {"kind", "product kind", "artikelsoort", "productsoort", "warentyp", "type de produit"}


def related(token, label):
    return token == label or (
        min(len(token), len(label)) >= 5 and
        (token.startswith(label) or token.endswith(label) or label.startswith(token) or label.endswith(token))
    )


def strong_words(value):
    return {word for word in words(value) if len(word) >= 4 and word.isalpha()}


def declared_kinds(evidence):
    return {value for field, separator, value in
            (segment.partition(": ") for segment in evidence.split(" | "))
            if separator and field.casefold() in KIND_FIELDS}


class ArticleKindReserve(MachineFunctionSearch):
    def __init__(self, catalog, lexical, mode):
        super().__init__(catalog, lexical)
        self.catalog = catalog
        self.roles = RoleRetrieval(catalog, lexical, "role_chars")
        self.maximum_rank = ARTICLE_KIND_MODES[mode]
        self.extra = mode in {"article_kind_extra", "article_kind_identity"}
        self.complete_identity = mode == "article_kind_identity"

    @lru_cache(maxsize=512)
    def supported(self, path, title, kind):
        for description in self.catalog.nodes[path].values():
            if self.complete_identity:
                labels = words(description)
                if (labels and "," not in description
                        and all(any(related(word, label) for word in title) for label in labels)
                        and all(any(related(word, label) for word in kind) for label in labels)):
                    return True
            else:
                for label in strong_words(description):
                    if any(related(word, label) for word in title) and any(related(word, label) for word in kind):
                        return True
        return False

    def retrieve_product(self, product, limit):
        width = min(limit, 8) if self.extra else limit
        original = super().retrieve_product(product, width)
        if len(original) != width or width < 8 or self.query(product) or self.supported_leaf(product):
            return original
        titles, descriptions = named_fields(product.evidence)
        kinds = declared_kinds(product.evidence)
        if len(titles) != 1 or not descriptions or len(kinds) != 1:
            return original
        title = frozenset(strong_words(next(iter(titles))))
        kind = frozenset(strong_words(next(iter(kinds))))
        if not title or not kind:
            return original
        known = {leaf for leaf, _ in original}
        ranked = self.roles.rank(product.evidence, product.language)[:self.maximum_rank]
        leaf = next((leaf for leaf, _ in ranked if leaf not in known and self.supported(leaf, title, kind)), None)
        if leaf is None:
            return original
        addition = (leaf, original[-1][1])
        if self.extra:
            return [*original, addition] if limit > width else original
        return [*original[:-1], addition]
