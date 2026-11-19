"""Resolve a unique standard-bearing catalogue title corroborated by the sold article."""

from collections import defaultdict
import re

from direct_title import UNCERTAIN, begins_with_name, words
from product_names import named_fields, normalized_name
from technical_retrieval import NEGATED, STANDARD, standard_keys


TRAITS = {
    "stainless": r"rvs|inox(?:ydable)?|stainless|edelstahl|rostfrei(?:er|em)?|a[24]",
    "steel": r"steel|staal|verenstaal|acier|stahl|federstahl",
    "zinc": r"verzinkt|galvani[sz]\w*|zingu[ée]\w*|verzink\w*|zinc coated",
    "hot zinc": r"thermisch verzinkt|galvanis\w* à chaud|hot[- ]dip(?:ped)?|feuerverzinkt",
    "brass": r"messing|brass|laiton",
    "copper": r"koper|cuivre|copper|kupfer",
    "aluminium": r"alumini?um|aluminum",
    "phosphate": r"gefosfateerd|phosphat\w*",
    "oxide": r"gezwart|black oxide|schwarzoxid\w*|noirci\w*",
    "coated": r"gecoat|coated|beschichtet|rev[êe]tu\w*",
    "plain": r"onbehandeld|blank|untreated|non trait[ée]\w*|unbehandelt",
}
TRAIT_PATTERNS = {name: re.compile(r"\b(?:" + expression + r")\b") for name, expression in TRAITS.items()}


def qualifiers(text):
    kinds = {name for name, pattern in TRAIT_PATTERNS.items() if pattern.search(text)}
    if "stainless" in kinds:
        kinds.discard("steel")
    if strength := re.search(r"\b(?:a[24](?:-?[578]0)?|[468]\.8|10\.9|12\.9)\b", text):
        kinds.add(strength[0].replace("-", ""))
    return kinds


class StandardEvidence:
    def __init__(self, catalog):
        self.title_paths = defaultdict(set)
        self.roles = defaultdict(set)
        for path in catalog.leaves:
            for label in catalog.nodes[path].values():
                title = normalized_name(label)
                if match := STANDARD.search(title):
                    role = words(title[:match.start()])
                    if len(role) >= 4:
                        self.title_paths[title].add(path)
                        self.roles[path].add(role)

    def choose(self, product):
        if product.reason:
            return None
        titles, descriptions = named_fields(product.evidence)
        if len(titles) != 1 or not descriptions:
            return None
        title = next(iter(titles))
        options = self.title_paths.get(title, ())
        standard = standard_keys(title)
        if len(options) != 1 or len(standard) != 1 or UNCERTAIN.search(title) or NEGATED.search(title):
            return None
        leaf = next(iter(options))
        traits = qualifiers(title)
        for evidence in descriptions:
            description = evidence.strip("[] ")
            if (UNCERTAIN.search(description[:200]) or NEGATED.search(description[:200])
                    or standard_keys(description) != standard or qualifiers(description) != traits
                    or not any(begins_with_name(words(description), role) for role in self.roles[leaf])):
                return None
        return leaf
