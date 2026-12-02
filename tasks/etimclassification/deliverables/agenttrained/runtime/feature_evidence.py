"""Identify explicitly named feature values in localized product evidence."""

from collections import defaultdict
from functools import lru_cache
import re

from .decisions import FEATURE_LIMIT, compact, label, numeric_options

DIMENSIONS = dict(zip("LHWBTPD", (
    "EF001438", "EF000040", "EF000008", "EF000008", "EF000049", "EF000049", "EF000049",
)))
DIMENSION_TEXT = re.compile(
    r"(?P<axes>[LHWBTDP]\s*[x×]\s*[LHWBTDP](?:\s*[x×]\s*[LHWBTDP])?)"
    r"\s*[)\]:=]*\s*(?P<first>\d+(?:[.,]\d+)?)\s*[x×]\s*(?P<second>\d+(?:[.,]\d+)?)"
    r"(?:\s*[x×]\s*(?P<third>\d+(?:[.,]\d+)?))?\s*(?P<unit>mm|cm|m)\b", re.I,
)
THREAD = re.compile(r"(?<!\w)M\s*(\d{1,3})\s*[x×]\s*(\d(?:[.,]\d+)?)(?![\w.,])", re.I)
CABLE_RANGE = re.compile(
    r"(?<!\w)(?:kabel|cable|câble)\s*(?:ø|⌀|Ø|diameter|durchmesser|diamètre)?\s*"
    r"(\d+(?:[.,]\d+)?)\s*(?:[–—-]|to|bis|tot|à)\s*(\d+(?:[.,]\d+)?)\s*mm\b", re.I,
)
PACKAGING = re.compile(
    r"(?<!\w)(?:verpackung|versandkarton|shipping carton|package dimensions|verzenddoos|"
    r"carton d[’']expédition|emballage|separat erhältlich|sold separately)(?!\w)", re.I,
)
SEPARATE_ITEM = re.compile(
    r"\b(?:separat\s+(?:erhältlich|angeboten\w*|bestellen|geliefert)|"
    r"separately\s+(?:sold|ordered|supplied)|sold\s+separately|optional[e]?|"
    r"apart\s+(?:verkrijgbaar|geleverd)|en\s+(?:option|variante)|vendu\s+séparément)\b", re.I,
)
ACCESSORY = re.compile(
    r"(?:^|[,;])\s*[^,:;]{0,95}\b(?:zubehör|accessory|accessoire|toebehoren)"
    r"\s*(?:(?:für|for|pour|voor)\s+|[,;.]|$)", re.I,
)
YES = frozenset(("yes", "true", "ja", "oui", "included", "présent", "aanwezig", "vorhanden"))
NO = frozenset(("no", "false", "nein", "nee", "non", "absent", "afwezig", "nicht vorhanden"))
LOGICAL_MARKERS = {
    "en": ("with", "without"),
    "de": ("mit", "ohne"),
    "nl": ("met", "zonder"),
    "fr": ("avec", "sans"),
}
FEATURE_ALIASES = {
    "EF000008": ("Breite",),
    "EF000040": ("Höhe",),
    "EF000049": ("Tiefe",),
    "EF001438": ("Länge",),
    "EF000551": ("Durchmesser",),
    "EF000015": ("Außendurchmesser",),
    "EF000065": ("Innendurchmesser",),
    "EF000116": ("RAL", "RAL-Nummer"),
    "EF003882": ("ähnlich RAL", "RAL ähnlich"),
    "EF005474": ("Schutzart", "IP-Schutzart"),
    "EF006755": ("geeignet für Schutzart",),
    "EF000025": ("halogenfrei",),
    "EF000003": ("Montageart", "Befestigungsart", "Einbauart"),
    "EF000007": ("Farbe",),
    "EF000136": ("Gehäusefarbe",),
    "EF002169": ("Material", "Werkstoff"),
    "EF001257": ("Werkstoffgüte",),
    "EF001596": ("Gehäusematerial", "Gehäusewerkstoff"),
    "EF005127": ("Bemessungsspannung", "Nennspannung"),
    "EF000227": ("Bemessungsstrom", "Nennstrom"),
    "EF004969": ("maximaler Leiterquerschnitt", "max Leiternennquerschnitt"),
    "EF001335": ("Nennquerschnitt",),
    "EF009349": ("Bemessungslichtstrom", "Lichtstrom"),
}
LOGICAL_TERMS = {
    "EF000118": {"de": ("Montageplatte",)},
    "EF006306": {"de": ("Schloss",), "en": ("lock",), "nl": ("slot",), "fr": ("serrure",)},
    "EF011099": {"de": ("Piktogramm",), "en": ("pictogram",), "nl": ("pictogram",), "fr": ("pictogramme",)},
    "EF005049": {"de": ("Gegenmutter",), "en": ("locknut",), "nl": ("contramoer",), "fr": ("contre-écrou",)},
    "EF000878": {"de": ("Zugentlastung",), "en": ("strain relief",), "nl": ("trekontlasting",),
                 "fr": ("serre-câble",)},
    "EF005905": {"de": ("Leuchtmittel", "Lichtquelle"), "en": ("light source",), "nl": ("lichtbron",),
                 "fr": ("source lumineuse",)},
    "EF001504": {"de": ("Busanschluss",), "en": ("bus connection",), "nl": ("busaansluiting",),
                 "fr": ("connexion bus",)},
    "EF001187": {"de": ("Deckel",), "en": ("cover",), "nl": ("deksel",), "fr": ("couvercle",)},
}
GERMAN_VALUES = {
    "White": ("weiß", "weiss"),
    "Black": ("schwarz",),
    "Grey": ("grau", "lichtgrau", "hellgrau"),
    "Orange": ("orange",),
    "Silver": ("silber", "silberfarben"),
    "Brown": ("braun",),
    "Blue": ("blau",),
    "Red": ("rot",),
    "Green": ("grün",),
    "Yellow": ("gelb",),
    "Plastic": ("kunststoff", "polyester", "thermoplast"),
    "Steel": ("stahl", "stahlblech", "verzinktes stahlblech"),
    "Stainless steel": ("edelstahl",),
    "Aluminium": ("aluminium",),
    "Brass": ("messing",),
    "Copper": ("kupfer",),
    "Metal": ("metall",),
    "Flush-mounted": ("unterputz", "unterputz montage", "unterputzmontage"),
    "Surface mounted": ("aufputz", "aufputz montage", "aufputzmontage"),
}


@lru_cache(maxsize=4096)
def field_spans(names):
    terms = "|".join(re.escape(name) for name in sorted(names, key=lambda name: (-len(name), name)))
    return re.compile(rf"(?<![\w/-])(?:{terms})\s*(?:[:=]\s*|(?=\s|[-+]?\d))", re.I)


def product_evidence(evidence, strict=False):
    for segment in re.split(r"\s*\|\s*|[\n;]|(?<=[.!?])\s+", evidence):
        if strict and SEPARATE_ITEM.search(segment):
            continue
        included = PACKAGING.split(segment, 1)[0].strip()
        if included:
            yield included


def axis_values(segments, locale=None):
    found = defaultdict(list)
    for segment in segments:
        for match in DIMENSION_TEXT.finditer(segment):
            axes = re.split(r"\s*[x×]\s*", match["axes"], flags=re.I)
            numbers = [match[key] for key in ("first", "second", "third") if match[key]]
            codes = [DIMENSIONS[axis.upper()] for axis in axes]
            if locale == "fr":
                codes = ["EF000008" if axis == "l" else code for axis, code in zip(axes, codes, strict=True)]
            if len(codes) != len(numbers) or len(set(codes)) != len(codes):
                continue
            for code, number in zip(codes, numbers, strict=True):
                found[code].append(f"{number} {match['unit']}")
    return found


def enumerated(catalog, spec, fragment, locale):
    value = compact(fragment)
    options = []
    for code in spec["values"]:
        entry = catalog["Value"].get(code)
        if entry is None:
            continue
        captions = {compact(name) for name in entry["labels"].values() if name}
        if locale == "de":
            captions.update(GERMAN_VALUES.get(entry["labels"].get("EN"), ()))
        if any(caption and (value == caption or value.startswith(caption + " ")) for caption in captions):
            options.append((code, label(entry, locale)))
    return options


def defined_value(catalog, feature_id, spec, locale, snippets, dimensions, strict=False):
    entry = catalog["Feature"][feature_id]
    kind = entry["type"]
    names = set(entry["labels"].values()).union(FEATURE_ALIASES.get(feature_id, ())) - {""}
    if strict and feature_id == "EF005457":
        names.add("Tiefe")
    values = {}

    def add(options):
        for value, caption in options:
            key = tuple(value) if isinstance(value, list) else value
            values.setdefault(key, (value, caption))

    for index, segment in enumerate(snippets):
        for match in field_spans(tuple(sorted(names))).finditer(segment):
            fragment = segment[match.end():].strip(" :=")
            if kind in {"Numeric", "Range"} and re.match(r"[-+]?\d", fragment):
                options = numeric_options(catalog, spec["unit"], kind, fragment)
                # A front-aligned measurement belongs to the field rather than a later property.
                aligned = [option for option in options if fragment.casefold().startswith(option[1].casefold())]
                if strict and not aligned and kind == "Range" and spec["unit"]:
                    fixed = numeric_options(catalog, spec["unit"], "Numeric", fragment)
                    aligned = [([value, value], caption) for value, caption in fixed
                               if fragment.casefold().startswith(caption.casefold())]
                add(aligned)
            elif kind == "Alphanumeric":
                add(enumerated(catalog, spec, fragment, locale))
            elif kind == "Logical":
                option = re.match(r"[\w]+(?:\s+vorhanden)?", fragment.casefold())
                if option:
                    answer = option.group()
                    if answer in YES or answer in NO:
                        add([(answer in YES, answer)])
        if kind == "Logical":
            for language, (positive, negative) in LOGICAL_MARKERS.items():
                terms = set(LOGICAL_TERMS.get(feature_id, {}).get(language, ()))
                terms.update(name[len(positive) + 1:] for name in names if name.lower().startswith(positive + " "))
                text = " " + compact(segment) + " "
                for term in filter(None, map(compact, terms)):
                    if f" {positive} {term} " in text:
                        add([(True, f"{positive} {term}")])
                    if f" {negative} {term} " in text:
                        add([(False, f"{negative} {term}")])
            if feature_id == "EF000025":
                match = re.search(r"\b(?:(nicht)\s+)?halogenfrei\b(?!\s*[:=])", segment, re.I)
                if match:
                    add([(not bool(match[1]), match.group())])
            if strict and feature_id == "EF013236" and index < 2 and (role := ACCESSORY.search(segment)):
                add([(True, role.group())])
        if feature_id == "EF005474":
            for found in re.finditer(r"\bIP\s*([\dxX]{2})(?!\w)", segment, re.I):
                add(enumerated(catalog, spec, "IP" + found[1], locale))
        if feature_id in {"EF007839", "EF003712"}:
            position = 1 if feature_id == "EF007839" else 2
            for found in THREAD.finditer(segment):
                add([(float(found[position].replace(",", ".")), found.group())])
        if feature_id == "EF005466" and kind == "Range":
            for found in CABLE_RANGE.finditer(segment):
                endpoints = [float(value.replace(",", ".")) for value in found.groups()]
                if endpoints[0] <= endpoints[1]:
                    add([(endpoints, found.group())])
    if kind == "Numeric":
        for dimension in dimensions.get(feature_id, ()):
            add(numeric_options(catalog, spec["unit"], kind, dimension))
    return list(values.values())[:FEATURE_LIMIT]
