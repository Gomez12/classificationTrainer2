"""Identify power-tool context using a literal item and one typed power source."""

import re
from collections import defaultdict

from tasks.ezbaseclassification.deliverables.agenttrained.runtime.catalog_evidence import literal


BRANCHES = {"battery": "17148/17149", "mains": "17148/17280", "fuel": "17148/17695"}
TITLE = {"name", "article name", "articlename", "artikel", "artikelbezeichnung", "désignation", "productnaam"}
POWER = {"motor", "moteur", "antrieb", "power source", "stroomvoorziening", "alimentation", "energieversorgung"}
PATTERNS = {
    "battery": re.compile(r"\b(?:batter(?:y|ie)|accu|akku|li[- ]ion)\b", flags=re.IGNORECASE),
    "mains": re.compile(r"\b(?:mains|corded|230\s*v(?:\b|/)|230/50\s*v|netstroom|secteur|netzstrom)\b", flags=re.IGNORECASE),
    "fuel": re.compile(r"\b(?:petrol|gasoline|diesel|benzine|benzin|essence)\b", flags=re.IGNORECASE),
}
TAILS = {
    "battery": ("with battery", "battery", "cordless", "accu", "met accu", "mit akku", "sur batterie"),
    "mains": ("electric", "corded", "elektrisch", "électrique"),
    "fuel": ("petrol", "gasoline", "diesel", "benzine", "benzin", "essence"),
}


class PowerIndex:
    def __init__(self, catalog):
        self.catalog = catalog
        choices = defaultdict(set)
        for leaf in catalog.leaves:
            branch = leaf.rsplit("/", 2)[0]
            if branch not in BRANCHES.values():
                continue
            for locale in catalog.languages:
                if caption := catalog.nodes[leaf].get(locale):
                    choices[locale, literal(caption)].add((branch, leaf))
        self.items = {key: rows for key, rows in choices.items() if len({branch for branch, _ in rows}) > 1}

    def propose(self, evidence, language, menu=None):
        power, titles = set(), set()
        for part in evidence.split(" | "):
            key, sep, value = part.partition(": ")
            if sep and value.strip():
                if literal(key) in POWER:
                    power.add(literal(value))
                elif literal(key) in TITLE:
                    titles.add(literal(value))
        if len(power) != 1 or len(titles) != 1:
            return None
        field, = power
        name, = titles
        supplies = [kind for kind, pattern in PATTERNS.items() if pattern.search(field)]
        if len(supplies) != 1:
            return None
        kind, = supplies
        locale = self.catalog.language(language)
        names = {name}
        for tail in TAILS[kind]:
            if name.endswith(f" {tail}"):
                names.add(name[:-len(tail)].rstrip(" ,(-"))
        if len(choices := [self.items[locale, caption] for caption in names if (locale, caption) in self.items]) != 1:
            return None
        options, = choices
        supply = BRANCHES[kind]
        selected = {leaf for branch, leaf in options if branch == supply}
        if len(selected) != 1:
            return None
        leaf, = selected
        if menu is not None:
            offered = set(menu)
            if leaf not in offered or len({branch for branch, path in options if path in offered}) < 2:
                return None
        return leaf
