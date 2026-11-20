"""Use corroborated standards and cutting angles for a scoped drill decision."""

from collections import defaultdict
import re

from explicit_review import ExplicitReview
from product_names import DESCRIPTION_FIELDS, TITLE_FIELDS, named_fields, normalized_name
from technical_retrieval import standard_keys
from typed_standard_gate import NUMERIC_STANDARD, STANDARD_FIELDS


TWIST = re.compile(r"\b(?:spiraalbor(?:en|tjes)|spiraalboor|spiralbohrer\w*|(?:twist|jobber)[- ]drills?|"
                   r"forets?\s+(?:spiral[ée]\w*|h[ée]lico[ïi]da\w*)|tr[ée]pans? en spirale)\b", re.I)
COUNTERSINK = re.compile(r"\b(?:verzinkboren|verzinkboor|kegelsenker\w*|countersink\w*|"
                         r"mèches? de fraisage|forets? à fraiser)\b", re.I)
RELATED = re.compile(
    r"\b(?:assortiment|assortment|boorset|borenset|bohrersatz|drill[- ]sets?|(?:set|kit|jeu)\s+(?:of|de|van|mit)|"
    r"center drill|spotting drill|centre drill|boortap|combi[- ]?(?:tap|drill)|"
    r"combined drill|step drill|trapboor|foret [ée]tag[ée]\w*|stufenbohrer|"
    r"depth stop|diepteaanslag|but[ée]e de profondeur|pilot drill|pilot pin|counterbore|kopverzinkboor|"
    r"boorhouder|drill holder|bit holder|porte[- ]mèche|centreerpen|replacement|compatible|"
    r"compatibel|kompatibel|opsteekverzinkboor|insteekverzinkboor|chamfer mill|fraise à chanfreiner)\b", re.I,
)
SOLID_CARBIDE = re.compile(r"\b(?:vhm|solid carbide|full carbide|volhardmetaal|vollhartmetall|carbure monobloc)\b", re.I)
HIGH_SPEED_STEEL = re.compile(r"\b(?:hss|hsse|high[- ]speed steel|schnellarbeitsstahl|acier rapide)\b", re.I)
OTHER_CARBIDE = re.compile(r"\b(?:carbide[- ]tipped|hartmetallbestückt|plaquette\w*|hardmetalen punt)\b", re.I)
ANGLE_VALUE = r"\b(\d{2,3})(?:[.,]0+)?\s*(?:°|degrees?\b|grad\b|graden\b|degr[ée]s?\b)"
ANGLE = re.compile(ANGLE_VALUE, re.I)
OWN_SINK_ANGLE = re.compile(r"\b(?:verzinkhoek|countersink angle|angle de fraisage|senkwinkel)"
                            r"\s*(?:(?:van|of|de)\s*|[:=]\s*)?" + ANGLE_VALUE, re.I)
DIN_SUFFIX = re.compile(r"\bdin[ -]*(\d{2,6})\s*-\s*([a-z])\b", re.I)
DIN_RN_FORM = re.compile(r"\b(din[ -]*(?:338|1897|6539))\s*rn\b", re.I)
DIN_FIELDS = {"din", "norme din", "dinnorm", "vacarme"}
ANGLE_FIELDS = {"angle", "cutting angle", "point angle", "included angle", "hoek", "verzinkhoek", "spitzenwinkel",
                "senkwinkel", "angle de fraisage", "angle de pointe", "angle de coupe", "angle galvanisé",
                "angle d'enfoncement", "angle d’enfoncement"}
MATERIAL_FIELDS = {"material", "tool material", "matériel d'outils", "matériel", "matériau",
                   "materiaal", "werkstoff", "schneidstoff", "matériel de découpe"}
KIND_FIELDS = {"kind", "type", "product type", "type de produit", "artikeltype", "produktart"}
COOLANT = re.compile(r"\b(?:internal coolant|internal cooling|coolant holes|coolant channels?|"
                     r"canaux de refroidissement|koelkanal\w*|inwendige koeling|innenkühl\w*)\b", re.I)
COOLANT_FIELDS = {"coolant feed", "internal coolant", "koelmiddeltoevoer", "refroidissement interne",
                  "innenkühlung"}
NEGATION = re.compile(r"\b(?:no|without|non|sans|ohne|geen|zonder)\b", re.I)
CARBIDE = re.compile(r"\b(?:carbide|carbure|hardmetall|hardmetaal|hm)\b", re.I)
TWIST_CATALOG = "14938/14939/15022/"
COUNTERSINK_CATALOG = "14938/14939/15057/"


def cutting_tool_title(evidence):
    names, descriptions = named_fields(evidence)
    return any(TWIST.search(value) or COUNTERSINK.search(value) for value in names | descriptions)


def standards(name, value):
    value = DIN_RN_FORM.sub(r"\1", value)
    found = {code for scheme, code in standard_keys(value) if scheme == "din"}
    for stem, suffix in DIN_SUFFIX.findall(value):
        found.discard(stem)
        found.add(f"{stem}-{suffix.lower()}")
    if not found and name in DIN_FIELDS and NUMERIC_STANDARD.fullmatch(value):
        found.add(value)
    return found


def angles(values):
    return {int(match.group(1)) for value in values for match in ANGLE.finditer(value)}


class StructuredCuttingTool:
    def __init__(self, catalog):
        self.guard = ExplicitReview()
        self.drills = defaultdict(set)
        self.countersinks = defaultdict(set)
        self.coolant_drills = set()
        for path in catalog.leaves:
            label = normalized_name(catalog.nodes[path]["nl-NL"])
            if path.startswith(TWIST_CATALOG) and TWIST.search(label):
                for code in standards("catalog", label):
                    self.drills[code, bool(SOLID_CARBIDE.search(label))].add(path)
            elif path.startswith(COUNTERSINK_CATALOG) and label.startswith("verzinkboor "):
                for angle in angles([label]):
                    self.countersinks[angle].add(path)
            elif path.startswith(TWIST_CATALOG) and label == "koelkanaalboor":
                self.coolant_drills.add(path)
        self.drill_codes = {code for code, _ in self.drills}

    def choose(self, product):
        if product.reason or self.guard.choose(product):
            return None
        fields = [(normalized_name(name), normalized_name(value))
                  for name, separator, value in (part.partition(": ") for part in product.evidence.split(" | "))
                  if separator]
        sold = [value for name, value in fields if name in TITLE_FIELDS | DESCRIPTION_FIELDS]
        kind = [value for name, value in fields if name in KIND_FIELDS]
        specification = [value for name, value in fields if name == "specification" or name.startswith("specification ")]
        if any(RELATED.search(value) for value in (*sold, *kind)):
            return None
        twist = any(TWIST.search(value) for value in sold)
        countersink = any(COUNTERSINK.search(value) for value in sold)
        if twist == countersink:
            return None
        declared = set().union(*(standards(name, value) for name, value in fields if name in STANDARD_FIELDS | DIN_FIELDS))
        described = set().union(*(standards("article", value) for value in sold))
        proof = [*sold, *(value for name, value in fields if name in MATERIAL_FIELDS)]
        if any(OTHER_CARBIDE.search(value) for value in proof):
            return None
        if twist:
            if any(COOLANT.search(value) for value in sold):
                options = self.coolant_options(fields, sold, specification)
            else:
                options = self.twist_options(described, declared, specification, proof)
        else:
            options = self.countersink_options(fields, sold, kind, specification, described, declared, proof)
        return next(iter(options)) if len(options) == 1 else None

    def twist_options(self, described, declared, specification, proof):
        explicit = (declared or set().union(*(standards("specification", value)
                                              for value in specification))) & self.drill_codes
        supplied = described & self.drill_codes
        if len(supplied) != 1 or supplied != explicit:
            return ()
        carbide = any(SOLID_CARBIDE.search(value) for value in proof)
        steel = any(HIGH_SPEED_STEEL.search(value) for value in proof)
        if carbide == steel:
            return ()
        return self.drills.get((next(iter(supplied)), carbide), ())

    def coolant_options(self, fields, sold, specification):
        typed = {value for name, value in fields if name in COOLANT_FIELDS}
        if typed & {"no", "non", "nee", "nein", "0", "false"} or any(
            COOLANT.search(value) and NEGATION.search(value) for value in sold
        ):
            return ()
        if typed & {"yes", "oui", "ja", "1", "true"} or any(
            COOLANT.search(value) and not NEGATION.search(value) for value in specification
        ):
            return self.coolant_drills
        return ()

    def countersink_options(self, fields, sold, kind, specification, described, declared, proof):
        if any(SOLID_CARBIDE.search(value) or CARBIDE.search(value) for value in proof):
            return ()
        normative = any(code.startswith("335") for code in described | declared)
        claimed = angles(sold)
        typed = angles([value for name, value in fields if name in ANGLE_FIELDS] + kind)
        explicit = {int(match.group(1)) for value in specification for match in OWN_SINK_ANGLE.finditer(value)}
        if not normative and not any(HIGH_SPEED_STEEL.search(value) for value in (*proof, *specification)):
            return ()
        independent = typed or explicit or (angles(specification) if normative else set())
        if not independent and any(code.startswith("335") for code in declared) and len(sold) > 1:
            if all(angles([value]) == claimed for value in sold):
                independent = claimed
        if len(independent) != 1 or claimed not in (set(), independent):
            return ()
        if not claimed and independent != explicit:
            return ()
        return self.countersinks.get(next(iter(independent)), ())
