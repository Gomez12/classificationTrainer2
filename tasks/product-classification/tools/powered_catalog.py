"""Use corroborated machine type and power source to distinguish catalog variants."""

from collections import defaultdict
from functools import lru_cache
import re

from machine_article_fields import PART_OR_HOST, collect, supported_power
from machine_evidence import POWER_GROUPS
from role_retrieval import words


POWER_TITLE_PREFIX = re.compile(r"\b(?:akku|accu)\s*[-–—]\s*(?=\w)", re.I)
WEAK_TOOL = {"machine", "gereedschap", "werkzeug", "outil", "tool", "equipment", "outillage", "maschine"}
MACHINE_ALIASES = {
    "vlakschuurmachine": ("ponceuse de surface", "sheet sander", "finishing sheet sander", "schuurmachine vlak"),
    "schuurmachine excentrisch": ("random orbital sander", "excenter sander", "ponceuse orbitale excentrique",
                                 "excenterschuurmachine"),
    "multi-machine, oscillerend": ("oscillating multitool", "outil multifonction oscillant", "multitool oscillant",
                                   "oscillerende multitool", "oszillierendes multifunktionswerkzeug"),
    "rechte slijpmachine": ("die grinder", "meuleuse axiale", "stiftslijper", "stab schleifer"),
    "haakse slijpmachine": ("disqueuse", "angular grinder", "meuleuse angulaire", "haakse slijper"),
    "boormachine haaks": ("perceuse angulaire", "right angle drill", "haakse boormachine"),
    "boorbreekhamer": ("combination rotary hammer", "perforateur burineur à modes combinés", "combi boorhamer"),
    "schrob- en zuigmachine": ("floor scrubber dryer", "scrubber drier", "autolaveuse aspirante",
                               "schrobzuigmachine"),
    "betontrilnaald": ("poker vibrator", "béton vibreur à aiguille", "rüttelflasche"),
    "grondstamper": ("tamping rammer", "stampfer boden", "compacteur pilon"),
}


def signature(value):
    return tuple(words(POWER_TITLE_PREFIX.sub("", value)))


class PoweredCatalogSearch:
    """Preserve the baseline shortlist and add one corroborated power-specific candidate."""

    def __init__(self, catalog, lexical, include_aliases=False):
        self.lexical = lexical
        self.names = defaultdict(set)
        self.leaves = defaultdict(set)
        self.stationary = set()
        for leaf in catalog.leaves:
            top, power, _, name = catalog.labels(leaf, "nl-NL")
            if not top or top.casefold() != "machines" or not name:
                continue
            power = (power or "").casefold()
            if power == "stationair machines":
                self.stationary.add(name.casefold())
            if power not in POWER_GROUPS.values():
                continue
            role = name.casefold()
            self.leaves[role, power].add(leaf)
            for local in catalog.nodes[leaf].values():
                tokens = signature(local)
                if tokens and (len(tokens) > 1 or len(tokens[0]) >= 5) and not (set(tokens) <= WEAK_TOOL):
                    self.names[tokens].add(role)
        if include_aliases:
            roles = {role for role, _ in self.leaves}
            for role, aliases in MACHINE_ALIASES.items():
                if role not in roles:
                    raise ValueError(f"No catalog machine for alias target {role}")
                for alias in aliases:
                    self.names[signature(alias)].add(role)

    def roles(self, value, offsets):
        tokens = signature(value)[:25]
        found = set()
        for offset in range(min(offsets, len(tokens))):
            for width in range(min(8, len(tokens) - offset), 0, -1):
                options = self.names.get(tokens[offset:offset + width])
                if options:
                    found.update(options)
                    break
        return found

    @lru_cache(maxsize=512)
    def supported_candidate(self, evidence):
        names, article, specs, declared = collect(evidence)
        if len(names) != 1 or not article or PART_OR_HOST.search(" ".join(names + article)):
            return None
        primary = self.roles(names[0], 1)
        corroborated = set().union(*(self.roles(value, 8) for value in article))
        if not corroborated:
            corroborated = set().union(*(self.roles(value, 3) for value in specs))
        roles = primary & corroborated
        if len(roles) != 1:
            return None
        powers = supported_power(names, article, declared)
        if len(powers) != 1:
            return None
        role, = roles
        power, = powers
        if power == "mains" and role in self.stationary:
            return None
        available = self.leaves.get((role, POWER_GROUPS[power]), ())
        return next(iter(available)) if len(available) == 1 else None

    def retrieve(self, evidence, limit, language):
        ranked = self.lexical.retrieve(evidence, limit, language)
        if len(ranked) != limit or limit <= 2:
            return ranked
        if not (candidate := self.supported_candidate(evidence)) or any(path == candidate for path, _ in ranked):
            return ranked
        return ranked[:-1] + [(candidate, ranked[-1][1])]
