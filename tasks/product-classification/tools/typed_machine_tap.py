"""Identify a catalog machine-tap variant from declared hole and thread features."""

from collections import defaultdict
import re

from explicit_review import ExplicitReview
from product_names import DESCRIPTION_FIELDS, TITLE_FIELDS, normalized_name


ROLE = re.compile(r"\b(?:machinetap(?:pen|s)?|machine[- ]taps?|maschinengewindebohrer\w*|"
                  r"tarauds?\s+(?:(?:à|pour)\s+)?machines?|tarauds?\s+mécaniques?)\b", re.I)
OTHER_ARTICLE = re.compile(
    r"\b(?:combi[ -]?(?:tap|drill)|boortap|tarauds?[- ]forets?|forets?[- ]tarauds?|"
    r"(?:tap|taraud)\s+(?:holder|chuck|adapter|set|kit|guide)|set of|jeu de tarauds|"
    r"machinetapset|tappenset|gewindebohrersatz|handtap\w*|hand[- ]taps?|handgewindebohrer|"
    r"tarauds?\s+(?:manuel\w*|à main)|compatible|compatibel|kompatibel|spare part|pièce de rechange|"
    r"porte[- ]tarauds?|taphouder|gewindebohrerhalter|eindsnijder|tarauds?\s+finisseurs?|finishing tap)\b", re.I,
)
HOLES = {
    "blind": re.compile(r"\b(?:blind(?:e)?(?: gaten| holes?)|trous? (?:aveugles?|borgnes?)|sackloch\w*)\b", re.I),
    "through": re.compile(r"\b(?:doorlopende(?: gaten)?|through[- ]holes?|trous? (?:débouchants?|traversants?)|"
                          r"durchgangs(?:loch|löcher)\w*)\b", re.I),
}
EXECUTION_HOLES = {"aveugle": "blind", "borgne": "blind", "traversant": "through", "débouchant": "through"}
BOTH_HOLES = re.compile(
    r"\b(?:blind\s+(?:and|&)\s+through[- ]holes?|through\s+(?:and|&)\s+blind holes?|"
    r"trous?\s+(?:aveugles?\s+et\s+(?:débouchants?|traversants?)|"
    r"(?:débouchants?|traversants?)\s+et\s+aveugles?)|blinde en doorlopende gaten|"
    r"sack- und durchgangslöcher)\b", re.I,
)
NEGATED_HOLE = re.compile(r"\b(?:not|sans|geen|ohne|nicht|unsuitable|inadapté)\b", re.I)
UNCERTAIN_HOLE = re.compile(r"\b(?:or|ou|of|oder|unknown|onbekend|unbekannt|inconnu)\b", re.I)
SUITABILITY = re.compile(r"\b(?:for|pour|voor|für|suitable|geschikt|convient|geeignet)\b", re.I)
HOLE_FIELDS = {"hole type", "hole style", "type de trou", "type de trous", "gattype", "type gat", "lochtyp",
               "bohrungsart"}
THREAD_FIELDS = {"thread type", "thread standard", "type de filetage", "zvm_type de filetage", "draadsoort",
                 "type schroefdraad", "schroefdraadtype", "gewindeart", "gewindetyp"}
THREAD_SIZE_FIELDS = {"thread size", "thread size (d1)", "dimension du filetage", "draadmaat", "gewindegröße"}
DIRECTION_FIELDS = {"cutting direction", "thread direction", "sens du filetage", "sens de coupe", "draadrichting",
                    "schroefdraadrichting", "schneidrichtung", "gewinderichtung"}
ROLE_FIELDS = {"kind", "type", "type de produit", "product type", "artikeltype", "artikelsoort", "produktart"}
YES = {"yes", "ja", "oui", "true", "1"}
NO = {"no", "nee", "nein", "non", "false", "0"}
LEFT = re.compile(r"\b(?:left(?:[- ]hand(?:ed)?)?|links(?:gewinde)?|gauche)\b", re.I)
RIGHT = re.compile(r"\b(?:right(?:[- ]hand(?:ed)?)?|rechts(?:gewinde)?|droite)\b", re.I)
METRIC = re.compile(r"\bm[ée]tri(?:sch\w*|que\w*|c\w*)\b", re.I)
FINE = re.compile(r"\b(?:mf|m[ée]tri(?:sch\w*|que\w*|c\w*)\s+(?:fijn|fin\w*|fein\w*)|"
                  r"metrisches feingewinde)\b", re.I)
TRAPEZOIDAL = re.compile(r"\b(?:trapezoidal|trapezium|trapézoïdale?|trapezgewinde)\b", re.I)
G_DESIGNATION = re.compile(r"\bg\s*\(\s*bsp\s*\)", re.I)
G_FRACTION = re.compile(r"\bg\s+[0-9]{1,2}\s*/\s*[0-9]{1,2}\b", re.I)
G_SIZE = re.compile(r"g\s*\d", re.I)
VARIANT_MENU = re.compile(r"\b(?:disponible en|available as|verkrijgbaar in|verfügbar als)\b", re.I)
VARIANT_NUMBER = re.compile(r"\b(?:no\.?|n[°º])\s*(\d{1,2})\b", re.I)
ACRONYMS = {
    "ba": "ba", "bsc": "bsc (rijwieldraad)", "bsf": "bsf", "bsp": "bsp (gasdraad)",
    "bspp": "rp (bspp)", "bspt": "bspt (conische gasdraad)", "bsw": "bsw (whitworth)",
    "npt": "npt", "nptf": "nptf", "nps": "nps", "npsf": "npsf", "npsm": "npsm",
    "pg": "pg", "unc": "unc", "unef": "unef", "unf": "unf", "vg": "vg (ventielschroefdraad)",
    "rd": "rd (knokkeldraad)",
}
ACRONYM_PATTERN = re.compile(r"\b(?:" + "|".join(ACRONYMS) + r")\b", re.I)


def hole_types(value):
    if BOTH_HOLES.search(value):
        return set(HOLES)
    return {kind for kind, pattern in HOLES.items() if pattern.search(value)}


def typed_holes(fields):
    yes, no = set(), set()
    for name, value in fields:
        if name in HOLE_FIELDS:
            if NEGATED_HOLE.search(value) or UNCERTAIN_HOLE.search(value):
                return set()
            yes.update(hole_types(value))
        elif name in {"exécution", "execution"} and value in EXECUTION_HOLES:
            yes.add(EXECUTION_HOLES[value])
        elif value in YES | NO and SUITABILITY.search(name):
            (yes if value in YES else no).update(hole_types(name))
    return yes if yes.isdisjoint(no) else set()


def thread_types(value):
    found = {ACRONYMS[match.group().lower()] for match in ACRONYM_PATTERN.finditer(value)}
    if G_DESIGNATION.search(value) or G_FRACTION.search(value) or value == "g":
        found.discard("bsp (gasdraad)")
        found.add("g")
    if TRAPEZOIDAL.search(value):
        found.add("trapezium")
    if FINE.search(value):
        found.add("metrisch fijn")
    elif value == "m" or METRIC.search(value):
        found.add("metrisch")
    return found


def presents_multiple_variants(fields):
    return any(
        VARIANT_MENU.search(value) and len(set(VARIANT_NUMBER.findall(value))) > 1
        for name, value in fields if name in DESCRIPTION_FIELDS or name.startswith("specification ")
    )


class TypedMachineTap:
    def __init__(self, catalog):
        self.guard = ExplicitReview()
        self.index = defaultdict(set)
        for leaf in catalog.leaves:
            label = catalog.nodes[leaf]["nl-NL"]
            if label.startswith("Machinetap voor "):
                usage, _, thread = label.partition(", ")
                holes = frozenset(hole_types(usage))
                if holes and thread:
                    self.index[holes, thread.casefold()].add(leaf)

    def choose(self, product):
        if product.reason:
            return None
        fields = [(normalized_name(name), normalized_name(value))
                  for name, separator, value in (part.partition(": ") for part in product.evidence.split(" | "))
                  if separator]
        sold = [value for name, value in fields if name in TITLE_FIELDS | DESCRIPTION_FIELDS]
        role_evidence = [*sold, *(value for name, value in fields if name in ROLE_FIELDS)]
        if (not any(ROLE.search(value) for value in sold)
                or any(OTHER_ARTICLE.search(value) for value in role_evidence)
                or presents_multiple_variants(fields)
                or self.guard.choose(product)):
            return None
        holes = typed_holes(fields)
        if not holes:
            return None
        stated_holes = [hole_types(value) for value in sold if not NEGATED_HOLE.search(value)]
        if any(types and types != holes for types in stated_holes):
            return None
        direction = [value for name, value in fields if name in DIRECTION_FIELDS | THREAD_FIELDS] + sold
        left, right = (any(pattern.search(value) for value in direction) for pattern in (LEFT, RIGHT))
        if left and right:
            return None
        declared_thread = set().union(*(thread_types(value) for name, value in fields if name in THREAD_FIELDS))
        sold_thread = set().union(*(thread_types(value) for value in sold))
        if any(G_SIZE.match(value) for name, value in fields if name in THREAD_SIZE_FIELDS):
            declared_thread.discard("bsp (gasdraad)")
            declared_thread.add("g")
        elif declared_thread == {"bsp (gasdraad)"} and sold_thread == {"g"}:
            declared_thread = sold_thread.copy()
        if left:
            declared_thread = {family + " links" for family in declared_thread}
            sold_thread = {family + " links" for family in sold_thread}
        if declared_thread and sold_thread and declared_thread != sold_thread:
            return None
        thread = declared_thread or sold_thread
        if len(thread) != 1:
            return None
        options = self.index.get((frozenset(holes), next(iter(thread))), ())
        return next(iter(options)) if len(options) == 1 else None
