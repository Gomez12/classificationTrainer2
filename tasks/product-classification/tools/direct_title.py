"""A conservative catalog lookup for an explicitly and consistently named article."""

from collections import defaultdict
import re
from unicodedata import normalize

from catalog_retrieval import TITLE_FIELDS
from title_retrieval import ADDITIONAL_TITLES, DESCRIPTIONS


UNCERTAIN = re.compile(
    r"\b(?:onbekend|onduidelijk|indéterminé|unbekannt|unklar|unknown|unspecified|"
    r"compatibel|compatible|kompatibel|compatibilité|fits|geschikt voor|passend für|adapté à)\b",
    re.IGNORECASE,
)
GENERIC = {
    "article", "artikel", "component", "onderdeel", "zubehör", "toebehoren", "accessoire",
    "accessory", "divers", "overig", "overige", "standard", "standaard",
}


def normalized_name(value):
    return " ".join(normalize("NFKC", value).casefold().strip(" .;").split())


def named_fields(evidence):
    titles, descriptions = set(), set()
    for item in evidence.split(" | "):
        field, separator, value = item.partition(": ")
        if not separator:
            continue
        name = field.casefold()
        if name in TITLE_FIELDS | ADDITIONAL_TITLES:
            titles.add(normalized_name(value))
        elif name in DESCRIPTIONS:
            descriptions.add(normalized_name(value))
    return titles, descriptions


def begins_with_name(description, name):
    return description == name or (
        description.startswith(name) and description[len(name)] in " ,.-:;(/"
    )


class DirectTitle:
    """Resolve only explicit names that uniquely match the pinned catalog."""

    def __init__(self, catalog):
        self.names = defaultdict(lambda: defaultdict(set))
        self.variants = defaultdict(set)
        for leaf in catalog.leaves:
            for language, label in catalog.nodes[leaf].items():
                name = normalized_name(label)
                if len(name) >= 5 and name not in GENERIC:
                    self.names[language.split("-", 1)[0]][name].add(leaf)
                    parent = leaf.rsplit("/", 1)[0]
                    self.variants[parent].add((leaf, name))

    def choose(self, product):
        if product.reason:
            return None
        titles, descriptions = named_fields(product.evidence)
        if len(titles) != 1 or not descriptions:
            return None
        title = next(iter(titles))
        if any(UNCERTAIN.search(value[:200]) for value in descriptions | titles):
            return None
        if not all(begins_with_name(description, title) for description in descriptions):
            return None
        if not any(len(description) > len(title) for description in descriptions):
            return None
        preferred = product.language.split("-", 1)[0]
        indexes = (self.names[preferred],) if preferred in self.names else self.names.values()
        paths = set().union(*(index.get(title, set()) for index in indexes))
        if len(paths) != 1:
            return None
        leaf = paths.pop()
        for other, variant in self.variants[leaf.rsplit("/", 1)[0]]:
            if other != leaf and begins_with_name(variant, title) and any(
                begins_with_name(description, variant) for description in descriptions
            ):
                return None
        return leaf
