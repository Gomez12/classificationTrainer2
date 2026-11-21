"""Use explicit article terms to distinguish support for catalog ancestors."""

from functools import lru_cache

from machine_function_search import MachineFunctionSearch
from product_names import named_fields
from role_retrieval import words
from weighted_article_search import WeightedArticleSearch


CATALOG_ANCESTOR_MODE = "catalog_ancestor_support"
DECLARED_FIELDS = {
    "power source", "aandrijving", "energieversorgung", "alimentation", "drive", "antrieb",
    "mounting type", "installation", "montage", "fixation", "fastening method", "finish",
    "surface finish", "afwerking", "traitement de surface", "oberfläche",
    "main material", "material", "materiaal", "werkstoff", "matière", "matériel",
}
GENERIC = set(
    "tool tools hand tools machine machines equipment gereedschap gereedschappen machines apparaten "
    "accessoire accessoires onderdelen toebehoren part parts fitting fittings materials material "
    "werkzeug werkzeuge gerate maschine maschinen outil outils outillage accessoire system set"
    .split()
)


def shared_terms(label, evidence):
    return {word for word in label if any(
        word == term or (min(len(word), len(term)) >= 5 and (word.startswith(term) or term.startswith(word)))
        for term in evidence)}


class CatalogAncestorSearch(MachineFunctionSearch):
    def __init__(self, catalog, lexical):
        super().__init__(catalog, lexical)
        self.catalog = catalog
        self.weighted = WeightedArticleSearch(catalog, lexical, "weighted_article_sealed")

    @lru_cache(maxsize=4096)
    def labels(self, path):
        parts = path.split("/")
        ancestors = (self.catalog.nodes["/".join(parts[:depth])] for depth in (2, 3))
        return {tag: {word for word in words(value) if len(word) >= 4} - GENERIC
                for tag, value in self.catalog.nodes[path].items()}, {
                    word for ancestor in ancestors for value in ancestor.values() for word in words(value)
                    if len(word) >= 5 and word not in GENERIC
                }

    def retrieve_product(self, product, limit):
        names, descriptions = named_fields(product.evidence)
        if len(names) != 1 or not descriptions or self.query(product) or self.supported_leaf(product):
            return super().retrieve_product(product, limit)
        primary = set(words(next(iter(names))))
        explicit = set().union(*(set(words(description)) for description in descriptions))
        for segment in product.evidence.split(" | "):
            key, separator, value = segment.partition(": ")
            if separator and key.strip().casefold() in DECLARED_FIELDS:
                explicit.update(words(value))
        if not explicit:
            return super().retrieve_product(product, limit)
        full = self.weighted.retrieve_product(product, max(32, limit * 2))
        if not full:
            return full
        scale = full[0][1]
        potential = []
        for path, score in full:
            terms, ancestors = self.labels(path)
            role = max((len(shared_terms(tokens, primary)) for tokens in terms.values()), default=0)
            support = len(shared_terms(ancestors, explicit - primary) | (ancestors & primary))
            boost = 0.11 * scale * min(support, 2) if role else 0
            potential.append((path, score + boost))
        return sorted(potential, key=lambda item: (-item[1], item[0]))[:limit]
