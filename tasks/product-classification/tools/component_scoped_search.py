"""Weight the named sold article when support fields describe included components."""

import re

from machine_function_search import MachineFunctionSearch
from product_names import named_fields
from role_retrieval import words
from weighted_article_search import WeightedArticleSearch


COMPONENT_SCOPE_MODE = "weighted_included_components"
SUPPLY = re.compile(
    r"\b(?:including|includes?|supplied with|delivered (?:complete )?with|comes with|"
    r"inclusief|geleverd met|wordt geleverd met|meegeleverd|livr[ée]e? avec|inclut|"
    r"mitgeliefert|lieferumfang|wird .*? mitgeliefert)\b", re.I
)
FEATURE_LIST = re.compile(r"\b(?:features?|caract[ée]ristiques?|eigenschappen|merkmale)\s+(?:including|includes|incluant|inclusief|mit)\b", re.I)
UNCERTAIN_SUPPLY = re.compile(
    r"\b(?:optionally|optional|sold separately|separately available|not included|optioneel|"
    r"afzonderlijk verkrijgbaar|niet inbegrepen|en option|vendu séparément|separat erhältlich)\b", re.I
)


def components_are_included(evidence):
    names, descriptions = named_fields(evidence)
    if len(names) != 1 or not descriptions:
        return False
    title = set(words(next(iter(names))))
    if not any(title & set(words(value)) for value in descriptions):
        return False
    for part in evidence.split(" | "):
        label, separator, value = part.partition(": ")
        if separator and label.casefold().startswith(("specification", "specificatie", "description", "omschrijving")):
            for sentence in re.split(r"[.;!?]\s+", value):
                if SUPPLY.search(sentence) and not (UNCERTAIN_SUPPLY.search(sentence) or FEATURE_LIST.search(sentence)):
                    return True
    return False


class ComponentScopedSearch(MachineFunctionSearch):
    def __init__(self, catalog, lexical):
        super().__init__(catalog, lexical)
        self.weighted = WeightedArticleSearch(catalog, lexical, "weighted_article_sealed")

    def retrieve_product(self, product, limit):
        if components_are_included(product.evidence):
            return self.weighted.retrieve_product(product, limit)
        return super().retrieve_product(product, limit)
