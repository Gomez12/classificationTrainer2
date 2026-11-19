"""Resolve a small set of machine titles with explicit power-source evidence."""

from collections import defaultdict
import re

from product_names import named_fields


MACHINE_NAMES = {
    "acculader": r"acculader|akku[- ]?ladegerät|battery charger|chargeur de batterie",
    "slagmoeraanzetter": r"slagmoer(?:sleutel|aanzetter)|impact wrench|schlagschrauber|clé à chocs",
    "slagschroevendraaier": r"slagschroevendraaier|impact driver|visseuse à chocs",
    "gazonmaaimachine": r"grasmaaier|gazonmaaier|gazonmaaimachine|lawn mower|rasenmäher|tondeuse à gazon",
    "heggenschaar": r"heggenschaar|heggenknipper|hedge trimmer|heckenschere|taille[- ]haie",
    "afkortzaagmachine": r"afkortzaag(?:machine)?|mit(?:re|er) saw|kappsäge|scie à onglet",
    "cirkelzaagmachine": r"cirkelzaag(?:machine)?|circular saw|kreissäge|scie circulaire",
    "decoupeerzaagmachine": r"decoupeerzaag(?:machine)?|jig ?saw|stichsäge|scie sauteuse",
}
TITLE_TYPES = {name: re.compile(r"\b(?:" + aliases + r")\b") for name, aliases in MACHINE_NAMES.items()}
ACCESSORY = re.compile(
    r"\b(?:adapter|compatible|fits|voor|for|pour|für|onderdeel|spare|replacement|toebehoren|"
    r"blade|zaagblad|mes|reservemes|koffer|case|accessoire|zubehör|behuizing|housing)\b"
)
VOLTAGE = re.compile(r"\b(\d{1,3}(?:[.,]\d+)?)\s?v\b")
BATTERY = re.compile(r"\b(?:accu\w*|akku\w*|cordless|batterie\w*|battery)\b")
MAINS = re.compile(r"\b(?:netspanning|mains|netzspannung|netzstrom|secteur|corded)\b")
COMBUSTION = re.compile(r"\b(?:[24][ -]?takt|benzine|benzin|petrol|gasoline|essence)\b")
AIR = re.compile(r"\b(?:pneumatisch\w*|pneumatic|pneumatique|perslucht|druckluft)\b")
PORTABLE = re.compile(r"\b(?:handcirkelzaag|handgedragen|draagbaar|draagbare|handheld|portable|portatif|handgeführt)\b")
ANGLE = re.compile(r"\b(?:haaks|haakse|right-angle|right angle|winkel|d['’]angle)\b")
SPECIAL_SAW = re.compile(
    r"\b(?:metaal|metal|métal|metall|table|bench|benchtop|"
    r"tafel\w*|tisch\w*|stationa[ir]\w*|stationär\w*|stationnaire|sur table)\b"
)
PART_DESCRIPTION = re.compile(
    r"\b(?:replacement part|spare part|fits only|only compatible|uitsluitend compatibel|"
    r"vervangingsonderdeel|ersatzteil|nur passend|pièce de rechange|seulement compatible)\b"
)
CHARGER_KIT = re.compile(
    r"\b(?:incl\.?|inclusief|including|inkl\.?|inbegrepen|bundle|kit|mitgeliefert|"
    r"inclus|compris|with (?:an? )?(?:included )?batter(?:y|ies))\b"
)
MAINS_VOLTAGES = {100, 110, 115, 120, 127, 208, 220, 230, 240, 380, 400, 415, 480}
POWER_GROUPS = {
    "battery": "accu gereedschap",
    "mains": "elektrisch gereedschap",
    "combustion": "motorisch gereedschap",
    "air": "pneumatisch gereedschap",
}


def machine_type(text):
    found = [name for name, matcher in TITLE_TYPES.items() if matcher.search(text)]
    if len(found) != 1:
        return None
    name = found[0]
    if name in {"slagmoeraanzetter", "slagschroevendraaier"} and ANGLE.search(text):
        return f"{name} haaks"
    return name


def power_sources(title, evidence):
    volts = [float(value.replace(",", ".")) for value in VOLTAGE.findall(title)]
    return {group for group, supported in (
        ("battery", BATTERY.search(title) or (any(0 < value <= 90 for value in volts) and BATTERY.search(evidence))),
        ("mains", MAINS.search(title) or any(value in MAINS_VOLTAGES for value in volts)),
        ("combustion", COMBUSTION.search(title)), ("air", AIR.search(title)),
    ) if supported}


class MachineEvidence:
    def __init__(self, catalog):
        self.paths = defaultdict(list)
        self.stationary = set()
        for leaf in catalog.leaves:
            hierarchy = [(text or "").casefold() for text in catalog.labels(leaf, "nl-NL")]
            if hierarchy[0] == "machines":
                self.paths[hierarchy[1], hierarchy[-1]].append(leaf)
                if hierarchy[1] == "stationair machines":
                    self.stationary.add(hierarchy[-1])

    def choose(self, product):
        if product.reason:
            return None
        titles, descriptions = named_fields(product.evidence)
        if len(titles) != 1 or not descriptions:
            return None
        title = next(iter(titles))
        item = machine_type(title)
        if not item or ACCESSORY.search(title) or any(
            machine_type(description) != item or PART_DESCRIPTION.search(description[:200]) for description in descriptions
        ):
            return None
        if item.endswith("zaagmachine") and any(SPECIAL_SAW.search(text) for text in descriptions | titles):
            return None
        if item == "acculader" and any(CHARGER_KIT.search(text) for text in descriptions | titles):
            return None
        powers = {"battery"} if item == "acculader" else power_sources(title, product.evidence.casefold())
        if len(powers) != 1:
            return None
        power = powers.pop()
        if power == "mains" and item in self.stationary and not PORTABLE.search(title):
            return None
        candidates = self.paths.get((POWER_GROUPS[power], item), ())
        return candidates[0] if len(candidates) == 1 else None
