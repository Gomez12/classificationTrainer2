"""A conservative catalog lookup for an explicitly and consistently named article."""

from collections import defaultdict
import re

from product_names import named_fields, normalized_name


UNCERTAIN = re.compile(
    r"\b(?:onbekend|onduidelijk|indéterminé|unbekannt|unklar|unknown|unspecified|"
    r"compatibel|compatible|kompatibel|compatibilité|fits|voor|for|pour|für|adapté à)\b",
    re.IGNORECASE,
)
GENERIC = {
    "article", "artikel", "component", "onderdeel", "zubehör", "toebehoren", "accessoire",
    "accessory", "divers", "overig", "overige", "standard", "standaard",
}
FORM_QUALIFIER = re.compile(
    r"^(?P<title>.+?) (?:met|with|avec|mit|zonder|without|sans|ohne) (?P<qualifier>.+)$"
)
PLASTIC_TERMS = {"kunststof", "plastic", "kunststoff", "matière plastique", "plastique"}
POLYMER_TERMS = {
    "pe", "hdpe", "ldpe", "pp", "pvc", "abs", "pet", "nylon",
    "polyethylene", "polyethyleen", "polyethylen", "polyéthylène",
    "polypropylene", "polypropyleen", "polypropylen", "polypropylène",
    "polyamide",
}


def begins_with_name(description, name):
    return description == name or (
        description.startswith(name) and description[len(name)] in " ,.-:;(/"
    )


def words(value):
    return " ".join(re.findall(r"[^\W_]+", normalized_name(value)))


class DirectTitle:
    """Resolve only explicit names that uniquely match the pinned catalog."""

    def __init__(self, catalog):
        self.names = defaultdict(lambda: defaultdict(set))
        self.variants = defaultdict(set)
        self.qualifiers = defaultdict(set)
        self.machine_branches = {path for path, labels in catalog.nodes.items()
                                 if "/" not in path and labels.get("nl-NL", "").casefold() == "machines"}
        for leaf in catalog.leaves:
            for language, label in catalog.nodes[leaf].items():
                name = normalized_name(label)
                if len(name) >= 5 and name not in GENERIC:
                    self.names[language.split("-", 1)[0]][name].add(leaf)
                    parent = leaf.rsplit("/", 1)[0]
                    self.variants[parent].add((leaf, name))
                    main, separator, qualifier = name.partition(",")
                    if not separator and (match := FORM_QUALIFIER.fullmatch(name)):
                        main, separator, qualifier = match["title"], " ", match["qualifier"]
                    if separator and (attribute := words(qualifier)):
                        self.qualifiers[main.strip()].add(f" {attribute} ")
                        if attribute in PLASTIC_TERMS:
                            self.qualifiers[main.strip()].update(f" {value} " for value in POLYMER_TERMS)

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
        if leaf.split("/", 1)[0] in self.machine_branches:
            return None
        if qualifiers := self.qualifiers.get(title):
            article = f" {words(product.evidence)} "
            if any(qualifier in article for qualifier in qualifiers):
                return None
        for other, variant in self.variants[leaf.rsplit("/", 1)[0]]:
            if other != leaf and begins_with_name(variant, title) and any(
                begins_with_name(description, variant) for description in descriptions
            ):
                return None
        return leaf
