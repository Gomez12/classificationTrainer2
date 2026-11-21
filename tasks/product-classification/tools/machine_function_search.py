"""Offer a powered-tool catalog branch when the supplied function is explicit."""

from collections import defaultdict
import re

from legacy_article_search import LegacyArticleSearch
from machine_evidence import BATTERY, POWER_GROUPS
from machine_article_fields import PART_OR_HOST, collect, supported_power


MACHINE_FUNCTION_MODE = "structured_machine_function"
HAMMER = re.compile(
    r"\b(?:(?:accu[- ]?)?combihamer|combi[- ]?boorhamer|boor[- ]?breekhamer|"
    r"boor[- ]+en[- ]+beitelhamer|kombi[- ]?hammer|"
    r"combination rotary hammer|perforateur[- ]burineur)\b", re.I
)
DRIVER = re.compile(
    r"\b(?:schroevendraaier|knikschroefmachine|elektrische schroevendraaier|"
    r"electric screwdriver|akku[- ]?schrauber|visseuse électrique)\b", re.I
)
DRIVE_FUNCTION = re.compile(
    r"\b(?:hamerboren|boren met slag|boorstand\w*|boorbereik\w*|hammer drill(?:ing)?|"
    r"schlagbohren|perçage à percussion)\b", re.I
)
CHISEL_FUNCTION = re.compile(
    r"\b(?:beitelen|beitelstand\w*|beitelfunctie\w*|chisel(?:ling)? mode|"
    r"meißelmodus|burinage)\b", re.I
)
HINGED_GRIP = re.compile(
    r"\b(?:knikmogelijkheid|knikstand\w*|knikbare handgreep|zwenkbare handgreep|"
    r"pivoting handle|articulated handle|schwenkbarer griff|poignée articulée)\b", re.I
)
TECHNICAL_FIELDS = {
    "aantal instelbare beitelstanden", "beitelfunctie", "hamerboren", "ideaal boorbereik beton",
    "boorstand", "boorbereik", "mechanische standen", "knikstand", "handgreep", "platform",
    "chisel mode", "hammer drilling", "handle type", "betriebsarten", "mode de burinage",
}
MEASURED_FUNCTIONS = ("vibratie ah hamerboren", "ideaal boorbereik beton", "boorbereik beton",
                      "trillingsniveau, hamerboren", "trillingsniveau, beitelen",
                      "max. boordiameter in beton", "optimale boordiameter in beton")
MEASURED_DRILLING = re.compile(r"\bboordiameter(?:\s+in\s+beton)?\b", re.I)
BATTERY_VOLTAGE_FIELDS = {"nominale accuspanning", "batterijspanning", "battery voltage", "akkuspannung",
                          "tension nominale batterie"}
SUPPLY_CORD_FIELDS = {"voedingskabel", "kabellengte", "mains cable length", "netzkabellänge",
                      "longueur du câble secteur"}
VOLT_VALUE = re.compile(r"^([0-9]{1,2}(?:[.,][0-9]+)?)\s*(?:v)?$", re.I)
CABLE_LENGTH = re.compile(r"^([0-9]+(?:[.,][0-9]+)?)\s*(?:m|meter|cm|mm)$", re.I)
FALSE_VALUE = re.compile(r"^(?:nee|no|non|nein|false|0|n\.?v\.?t\.?|onbekend)$", re.I)
NEGATED = re.compile(r"\b(?:geen|niet|zonder|no|not|sans|kein|ohne)\b", re.I)
ZERO_MEASUREMENT = re.compile(r"^0+(?:[.,]0+)?(?:\s*[a-zµ°][\w/²³^.-]*)?$", re.I)
FUNCTION_FIELDS = {"beitelfunctie", "chisel mode", "meißelmodus", "mode de burinage",
                   "boorstand", "hamerboren", "hammer drilling"}
GRIP_FIELDS = {"knikstand", "handgreep", "handle type"}
FIXED_GRIP = re.compile(r"\b(?:vaste (?:rechte )?(?:hand)?greep|fixed (?:straight )?handle|"
                        r"poignée rigide|starrer griff)\b", re.I)
BATTERY_DETAIL = re.compile(r"\b(?:ingebouwd\w*|geïntegreerd\w*|built[- ]in|integrated|"
                            r"eingebaut\w*|intégré\w*)\s+(?:[\d,.]+\s*ah\s+)?"
                            r"(?:li[- ]ion[- ]?)?(?:accu|battery|akku|batterie)\b", re.I)


def details(evidence, specifications):
    parts = list(specifications)
    for segment in evidence.split(" | "):
        name, marker, value = segment.partition(": ")
        field = name.strip().casefold()
        if marker and field in {"specificationheader", "specification", "specificatie", "spécification"}:
            parts.append(value[:480])
        if (marker and (field in TECHNICAL_FIELDS or field.startswith(MEASURED_FUNCTIONS))
                and value.strip() and not absent_function(value.strip())):
            parts.append(segment[:150])
    return " | ".join(parts)


def absent_function(value):
    return bool(FALSE_VALUE.fullmatch(value) or ZERO_MEASUREMENT.fullmatch(value) or NEGATED.match(value))


def declared_function_disabled(evidence, fields, fixed_grip=False):
    for segment in evidence.split(" | "):
        label, separator, value = segment.partition(": ")
        if separator and label.strip().casefold() in fields:
            value = value.strip()
            if absent_function(value) or (fixed_grip and FIXED_GRIP.search(value)):
                return True
    return False


def positive_function(pattern, evidence):
    for match in pattern.finditer(evidence):
        lead = re.split(r"[.!?;|]", evidence[max(0, match.start() - 28):match.start()])[-1]
        if not NEGATED.search(lead):
            return True
    return False


def declared_article_power(evidence):
    power = set()
    for segment in evidence.split(" | "):
        name, separator, value = segment.partition(": ")
        if not separator:
            continue
        field = name.strip().casefold()
        if field in BATTERY_VOLTAGE_FIELDS and (match := VOLT_VALUE.fullmatch(value.strip())):
            if 0 < float(match[1].replace(",", ".")) <= 90:
                power.add("battery")
        if field in SUPPLY_CORD_FIELDS and (match := CABLE_LENGTH.fullmatch(value.strip())):
            if float(match[1].replace(",", ".")) > 0:
                power.add("mains")
    return power


class MachineFunctionSearch(LegacyArticleSearch):
    def __init__(self, catalog, lexical):
        super().__init__(lexical, "legacy_article_confirmed")
        options = defaultdict(list)
        for leaf in catalog.leaves:
            top, power, _, role = (value.casefold() if value else "" for value in catalog.labels(leaf, "nl-NL"))
            if top == "machines" and role in {"boorbreekhamer", "knikschroefmachine"}:
                options[role, power].append(leaf)
        self.options = {pair: paths[0] for pair, paths in options.items() if len(paths) == 1}

    def supported_leaf(self, product):
        names, descriptions, specifications, declared = collect(product.evidence)
        if product.reason or len(names) != 1 or not descriptions:
            return None
        name, = names
        if PART_OR_HOST.search(" ".join(names + descriptions)):
            return None
        mechanism = details(product.evidence, specifications)
        power = supported_power(names, descriptions, declared) | declared_article_power(product.evidence)
        if HAMMER.search(name) and all(HAMMER.search(value) for value in descriptions):
            drilling = positive_function(DRIVE_FUNCTION, mechanism) or positive_function(MEASURED_DRILLING, mechanism)
            if (not drilling or not positive_function(CHISEL_FUNCTION, mechanism)
                    or declared_function_disabled(product.evidence, FUNCTION_FIELDS)):
                return None
            role = "boorbreekhamer"
        elif DRIVER.search(name) and all(DRIVER.search(value) for value in descriptions):
            if (not positive_function(HINGED_GRIP, mechanism)
                    or declared_function_disabled(product.evidence, GRIP_FIELDS, fixed_grip=True)):
                return None
            if BATTERY.search(" ".join(names + descriptions + declared)) or BATTERY_DETAIL.search(mechanism):
                power.add("battery")
            role = "knikschroefmachine"
        else:
            return None
        if len(power) != 1:
            return None
        group, = power
        return self.options.get((role, POWER_GROUPS[group]))

    def retrieve_product(self, product, limit):
        previous = super().retrieve_product(product, limit)
        if len(previous) != limit or limit < 4 or self.query(product) is not None:
            return previous
        leaf = self.supported_leaf(product)
        if not leaf or leaf in dict(previous):
            return previous
        return previous[:2] + [(leaf, previous[2][1])] + previous[2:-1]
