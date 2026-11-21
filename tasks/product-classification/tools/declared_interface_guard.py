"""Check pipe fitting and hand tool variants using declared interface evidence."""

import re

from catalog_qualifier_guard import CatalogQualifierGuard, declared_qualifiers
from cross_field_catalog import REFERENCE
from product_names import named_fields


WRENCH_SIZE = {"sleutelwijdte", "spanner size", "wrench size", "schlüsselweite", "ouverture de clé"}
METRIC_WIDTH = re.compile(r"\d{1,3}(?:[.,]\d+)?(?:\s*[×x]\s*\d{1,3}(?:[.,]\d+)?)+\s*mm\b", re.I)
WRENCH_TITLE = re.compile(r"^(?:pijpsleutel|tube spanner|rohrsteckschlüssel|cl[ée] [àa] tube)\b", re.I)
DOUBLE_ENDED = re.compile(r"\b(?:dubbelzijdig\w*|double[- ]ended|doppelseitig\w*|double embout)\b", re.I)
STEEL_BODY = re.compile(r"\b(?:[\w-]*staalbuis|stalen buis|steel tube|pr[äa]zisionsstahlrohr|tube d[’']acier)\b", re.I)
NONSPARKING = re.compile(r"\b(?:vonkvrij\w*|non[- ]sparking|spark[- ]free|funkenfrei\w*|antid[ée]flagrant\w*|atex)\b", re.I)
INSULATED = re.compile(r"\b(?:vde|isolation [ée]lectrique|elektrisch\w* isolier\w*|insulated|ge[iï]soleerd\w*|vde[- ]?isolatie)\b", re.I)
UNCONFIRMED_SUPPLY = re.compile(
    r"\b(?:bestelregel (?:nog )?(?:onbekend|niet bevestigd)|niet (?:gekozen|geselecteerd)|"
    r"bevestigt de bestelregel nog niet|chosen item is (?:unknown|unconfirmed)|unconfirmed order line|"
    r"livraison reste [àa] confirmer|artikel noch nicht ausgew[äa]hlt)\b", re.I)
REDUCER_TITLE = re.compile(r"^verloopnippels?\b", re.I)
THREAD_END_FIELDS = {f"binnendraad/buitendraad{side}": side for side in (1, 2)}
THREAD_STANDARD_FIELDS = {f"draadsoort{side}": side for side in (1, 2)}


def fields(evidence):
    parsed = {}
    for part in evidence.split(" | "):
        key, separator, value = part.partition(": ")
        if separator:
            parsed.setdefault(key.casefold().strip(), set()).add(value.casefold().strip())
    return parsed


class DeclaredInterfaceGuard:
    def __init__(self, catalog):
        self.catalog = catalog
        self.qualifiers = CatalogQualifierGuard(catalog)

    def compare(self, evidence, prediction, candidates):
        if prediction is None or prediction not in candidates:
            return {}, {}, None
        titles, descriptions = named_fields(evidence)
        if len(titles) != 1 or UNCONFIRMED_SUPPLY.search(evidence):
            return {}, {}, None
        title, = titles
        if REFERENCE.search(title):
            return {}, {}, None
        showing = self.catalog.nodes[prediction]["nl-NL"].casefold()
        recorded = fields(evidence)
        if WRENCH_TITLE.match(title):
            measure = {match.group().replace(" ", "").replace("×", "x")
                       for key in WRENCH_SIZE for value in recorded.get(key, ())
                       if (match := METRIC_WIDTH.fullmatch(value))}
            text = {match.group().replace(" ", "").replace("×", "x")
                    for value in descriptions for match in METRIC_WIDTH.finditer(value)}
            body = " ".join(value for key, values in recorded.items() if key.startswith(("specification", "specificatie"))
                            for value in sorted(values))
            if (len(measure) == 1 and measure <= text and showing == "pijpsleutel"
                    and DOUBLE_ENDED.search(body) and STEEL_BODY.search(body)
                    and not (NONSPARKING.search(evidence) or INSULATED.search(evidence))):
                return self.offer(candidates, "wrench_scale", "metric", "unspecified",
                                  lambda path: self.catalog.nodes[path]["nl-NL"].casefold() == "pijpsleutel metrisch")
        if (REDUCER_TITLE.match(title) and showing.startswith("verloopnippel ") and "euroconus" in showing
                and all(recorded.get(key) == {"buitendraad"} for key in THREAD_END_FIELDS)
                and all(recorded.get(key) in ({"bspt"}, {"npt"}) for key in THREAD_STANDARD_FIELDS)
                and (material := declared_qualifiers(evidence).get("material"))):
            return self.offer(candidates, "thread_interface", "two_standard_tapered_male_threads", "eurocone",
                              lambda path: self.catalog.nodes[path]["nl-NL"].casefold().startswith("verloopnippel buiten/buiten,")
                              and self.qualifiers.profile(path).get("material") == material)
        return {}, {}, None

    @staticmethod
    def offer(candidates, dimension, supported, selected, matches):
        options = [path for path in candidates if matches(path)]
        if len(options) != 1:
            return {dimension: supported}, {}, None
        return {dimension: supported}, {dimension: (supported, selected)}, options[0]
