"""Resolve narrowly corroborated sold article roles after semantic abstention."""

from collections import defaultdict
import re

from product_names import DESCRIPTION_FIELDS, TITLE_FIELDS

DISPLAY = re.compile(r"\b(?:porte[- ]d[ée]pliants?|pr[ée]sentoir mural|wall[- ]mounted brochure (?:rack|holder)|folderrek)\b", re.I)
DISPLAY_FORMAT = re.compile(r"\b(?:din[ -]?)?a[456]\b", re.I)
DISPLAY_USE = re.compile(r"\b(?:brochures?|d[ée]pliants?|porte[- ]d[ée]pliants?|leaflet|folder(?:houders?|rek|s)?)\b", re.I)
WALL = re.compile(r"\b(?:mural|wall[- ]mounted|wandmontage|wandhouder|murale|wandbevestiging)\b", re.I)
PAVER = re.compile(r"\b(?:marteau de (?:paveur|pavage)|stratenmakershamer|pavers?[’']? hammer)\b", re.I)
PAVER_USE = re.compile(r"\b(?:pavage|paving|straatstenen|pav[ée]s|fendre les pierres)\b", re.I)
PAVER_VARIANT = re.compile(
    r"\b(?:rh[ée]nan\w*|berlinois\w*|rhein\w*|rhine|berlin\w*|glasvezel\w*|fibre de verre|fibreglass|"
    r"fiberglass|caoutchouc|rubber|[ée]lastom[èe]re|gummiblock|eschenstiel|"
    r"ash(?:[ -]wood)?[ -](?:handle|shaft)|(?:handle|shaft) (?:of |made of )?(?:ash|ashwood)|"
    r"manche(?: [\w-]+){0,4} (?:en |de )(?:bois de )?fr[êe]ne|(?:essen|essenhouten)[ -]steel)\b", re.I
)
BIT_BOX = re.compile(r"\b(?:bo[îi]te [àa] embouts|bit[- ]?box|coffret d[’']embouts|"
                     r"schroefbitset|screwdriver bit set|bitsets?)\b", re.I)
BIT_CONTENT = re.compile(r"\b(?:contenu|contains|contents|set includes|kit contents|inhoud|set bevat)\b", re.I)
PROFILES = {
    "cross": re.compile(r"\b(?:phillips|ph[- ]?[123])\b", re.I),
    "pozidriv": re.compile(r"\b(?:pozidriv|pz[- ]?[123])\b", re.I),
    "star": re.compile(r"\b(?:torx|tx[- ]?[0-9]{1,2})\b", re.I),
    "slot": re.compile(r"\b(?:slotted|fente|zaagsnede|is[- ]?[0-9]|sl[- ]?[0-9])", re.I),
    "hexagon": re.compile(r"\b(?:inbus|allen|hexagonal[e]?|hexagon drive)\b", re.I),
}
REFERENCE_ONLY = re.compile(r"\b(?:empty|vide|leeg|only compatible|compatible with|compatibel met|"
                            r"vendu s[ée]par[ée]ment|sold separately|los verkrijgbaar)\b", re.I)
REFERENCE_EVIDENCE = re.compile(
    r"\b(?:aucun embout|sans embouts?|embouts? non (?:fourni|compris)|no bits (?:are )?(?:supplied|included)|"
    r"zonder bits|gabarit de r[ée]f[ée]rence|printed (?:chart|reference)|reference drawing|"
    r"compatible profiles?|compatible profile references|le bordereau ne pr[ée]cise pas|"
    r"article fourni non identifi[ée]|actual replacement item remains unidentified)\b", re.I
)
PAVER_PART = re.compile(
    r"\b(?:replacement handle|spare handle|handle only|manche de rechange|losse steel|vervangingssteel)\b", re.I
)
ROLE_NAMES = {"display": "Folderrek", "paver": "Stratenmakershamer", "bits": "Bitset"}


def role_fields(evidence):
    title, description, details = [], [], []
    for segment in evidence.split(" | "):
        name, separator, value = segment.partition(": ")
        field = name.casefold().strip()
        if not separator:
            continue
        if field in TITLE_FIELDS:
            title.append(value)
        elif field in DESCRIPTION_FIELDS:
            description.append(value)
        elif field.startswith(("specification", "specificatie")) or field in {"contents", "contenu", "inhoud"}:
            details.append(f"{name}: {value}")
    return tuple(dict.fromkeys(title)), " ".join(description), " ".join(details)


class CorroboratedArticleRole:
    def __init__(self, catalog):
        roles = defaultdict(list)
        for leaf in catalog.leaves:
            labels = catalog.nodes[leaf]
            if (name := labels.get("nl-NL")) in ROLE_NAMES.values():
                roles[name].append(leaf)
        self.options = {key: roles[label][0] for key, label in ROLE_NAMES.items() if len(roles[label]) == 1}

    def choose(self, product):
        names, description, details = role_fields(product.evidence)
        if product.reason or len(names) != 1 or not description or not details:
            return None
        title, = names
        body = " ".join((title, description, details))
        if REFERENCE_ONLY.search(body) or REFERENCE_EVIDENCE.search(body):
            return None
        if (DISPLAY.match(title) and (DISPLAY.search(description) or DISPLAY_USE.search(description))
                and WALL.search(details) and DISPLAY_FORMAT.search(details)):
            return self.options.get("display")
        if (PAVER.match(title) and (PAVER.search(description) or "straathamer" in description.casefold())
                and PAVER_USE.search(details) and not PAVER_PART.search(title)
                and not PAVER_VARIANT.search(product.evidence)):
            return self.options.get("paver")
        if (BIT_BOX.match(title) and BIT_BOX.search(description) and BIT_CONTENT.search(details)
                and sum(bool(pattern.search(details)) for pattern in PROFILES.values()) >= 2):
            return self.options.get("bits")
        return None
