"""Resolve catalog tool variants when sold role and typed drive features agree."""

from collections import defaultdict
import re

from explicit_review import ExplicitReview
from product_names import DESCRIPTION_FIELDS, TITLE_FIELDS, named_fields, normalized_name


BIT = re.compile(r"\b(?:bits?|embouts?|schrauberbits?)\b", re.I)
SOCKET = re.compile(r"\b(?:slagdopsleutels?|dopsleutels?|douilles?|sockets?|steckschlüsseln?|"
                    r"steckschlüsseleinsätze?|schraubendrehereinsätze?)\b", re.I)
IMPACT = re.compile(r"\b(?:slag(?:dop|sleutel)\w*|chocs?|impact|kraftsteck|schlagschrauber|kraftschrauber)\w*\b", re.I)
SCREWDRIVER_SOCKET = re.compile(r"\b(?:schroevendraaierdop\w*|douilles?\s+(?:à\s+)?tournevis|"
                                r"screwdriver[- ](?:bit[- ])?sockets?|schraubendrehereinsätze?)\b", re.I)
SET = re.compile(r"\b(?:set|sets|jeu|jeux|coffret|satz|bits(?:set|atz)|doppenset|"
                 r"\w*dopsleutelset)\b", re.I)
SPECIAL = re.compile(r"\b(?:compatible|compatibel|kompatibel|fits only|fits most|accessory adapter|"
                     r"bithouder|bit holder|porte[- ]embout|adapter|adaptor|adaptateur|verloop|"
                     r"articulation|cardan|swivel|magnet\w*|magnét\w*|thin wall|dunwandig|paroi mince|"
                     r"dubbel|double[- ]ended|double face|torx plus|kogelkop|ball[- ]end|tête sphérique|"
                     r"avec trou|met gat|tamper[- ]proof|surface drive|whitworth|"
                     r"socket head (?:cap )?screws?|vis à six pans creux|écrous? d['’]essieu|"
                     r"axle[- ]nut|asmoer\w*)\b", re.I)
ELECTRICAL = re.compile(r"\b(?:vde|iec\s*60900|en\s*60900|isolant\w*|isol[ée]\w*|"
                        r"ge[ïi]soleer\w*|insulat\w*|[1-9]\d{2,3}\s*v)\b", re.I)
ELECTRICAL_CERT = re.compile(r"\b(?:vde|(?:iec|en)\s*60900)\b", re.I)
NONSPARKING = re.compile(r"\b(?:non[- ]sparking|sparks?[- ]free|antid[ée]flagrant|"
                        r"vonkvrij|vonkarm|funkenfrei)\w*\b", re.I)
FERROUS = re.compile(r"\b(?:acier|steel|staal|stahl|crv)\b", re.I)
NONFERROUS = re.compile(r"\b(?:bronze|titanium|titane|titaan|beryllium|copper|cuivre|koper)\b", re.I)
ENGLISH_PROFILE = re.compile(r"\bdrive:\s*(twelve[- ]sided|six[- ]sided|twelve[- ]point|"
                             r"six[- ]point|hexagon(?:al)?|torx)\b", re.I)
SPARK_PLUG = re.compile(r"\b(?:spark[- ]plug|bougiedop\w*|douilles?\s+pour\s+bougies?|"
                        r"zündkerzen\w*)\b", re.I)
CENTERING_PLATE = re.compile(r"\b(?:plaques?\s+d['’]écartement|plaques? de centrage|"
                             r"centering plates?)\b", re.I)
PIPE_SOCKET = re.compile(r"\b(?:douilles?\s+à tuyauter|flare[- ]nut sockets?)\b", re.I)
PIERCED_BIT = re.compile(r"\b(?:perc[ée]e?s?|perfor[ée]e?s?|bore hole|pierced)\b", re.I)
DISTINCT_PROFILE = {
    "pozidriv": r"\b(?:pozidriv|pz[ -]?\d{1,2})\b",
    "phillips": r"\b(?:phillips|ph[ -]?\d{1,2})\b",
    "external torx": r"\b(?:uitwendig torx|(?:e[- ]?torx|torx[- ]?e)|torx externe|external torx|außen torx)\b",
    "torx": r"\b(?:torx|t(?:x)?[- ]?\d{1,2})\b",
    "hex": r"\b(?:zeskant|6[- ]?kant|6 pans|six pans|hex(?:agon(?:al)?)?|six[- ](?:point|sided)|sechskant)\b",
    "twelve point": r"\b(?:twaalfkant|12[- ]?kant|12 pans|douze pans|twelve[- ](?:point|sided)|zwölfkant)\b",
    "slotted": r"\b(?:zaagsnede|à fente|slotted|schlitz)\b",
}
PROFILES = {key: re.compile(pattern, re.I) for key, pattern in DISTINCT_PROFILE.items()}
DRIVE_MEASURE = re.compile(r"\b(1/4|3/8|1/2|3/4|5/16|1 1/2|1)\s*(?:[\"″]|''|inch|duim|po\b|$)", re.I)
LENGTH = {
    "long": re.compile(r"\b(?:lang(?:e)?|long(?:ue|ues)?|extra[- ]long|xl|extra longue)\b", re.I),
    "deep": re.compile(r"\b(?:diep|profond(?:e)?|deep(?:[- ]well)?|tief)\b", re.I),
}
METRIC_SIZE = re.compile(r"\b(?:metrisch\w*|métrique\w*|metric|\d+(?:[.,]\d+)?\s*mm)\b", re.I)
IMPERIAL_SIZE = re.compile(r"\b(?:\d+\s*/\s*\d+|\d+)\s*(?:[\"″]|''|inch(?:es)?|duim)(?=\W|$)|"
                           r"\b(?:inch|inches|duim)\b", re.I)
PROFILE_FIELDS = {"profil", "profil 1", "profile", "point profile", "tip type", "drive profile", "profiel",
                  "aandrijvingstype", "systeem", "système d'aération", "profilart", "torx", "kopfprofil"}
MOUNT_FIELDS = {"carré d'entraînement", "carré d’entraînement", "square drive", "drive size", "drive square",
                "aansluiting", "diamètre de raccordement", "inch square drive", "aansturing", "antriebsvierkant",
                "embase d'entraînement, carrée [inch]", "embase d’entraînement, carrée [inch]",
                "tool connection size"}
WORK_SIZE_FIELDS = {"ouverture de clé", "taille de clé 1", "wrench size", "socket size", "schlüsselweite",
                    "sleutelwijdte", "profil 2", "size system", "unit system", "key width"}
LENGTH_FIELDS = {"désignation des longueurs", "length type", "length designation", "uitvoering lengte", "längenausführung"}
CERT_FIELDS = {"attribut de fonction 1", "isolation", "norme", "standard", "din", "iso", "agréments"}
MATERIAL_FIELDS = {"material", "matériel 1", "matériau", "materiaal", "werkstoff"}
SETS = "10838/11204/11306/"
SOCKETS = {"socket": "10838/11204/11208/", "impact": "10838/11204/11447/"}
NONSPARKING_SOCKETS = "10838/14758/14817/"
BITS = "10838/11035/11038/"
BIT_LABELS = {"pozidriv": "pozidriv", "phillips": "phillips", "torx": "torx", "slotted": "zaagsnede"}
SOCKET_LABELS = {"hex": "zeskant", "twelve point": "twaalfkant", "external torx": "uitwendig torx"}


def looks_like_drive_tool(evidence):
    names, descriptions = named_fields(evidence)
    return any(BIT.search(value) or SOCKET.search(value) or SCREWDRIVER_SOCKET.search(value)
               for value in names | descriptions)


def detected(texts, patterns):
    return {trait for text in texts for trait, pattern in patterns.items() if pattern.search(text)}


def working_profiles(values):
    found = detected(values, PROFILES)
    if "external torx" in found:
        found.discard("torx")
    return found


def drive_sizes(values):
    return {matched.group(1) for text in values for matched in DRIVE_MEASURE.finditer(text)}


def field_values(fields, names):
    return [value for name in names for value in fields[name]]


def socket_safety(sold, fields, specification):
    typed = [*field_values(fields, CERT_FIELDS), *specification]
    evidence = [*sold, *typed]
    return (any(ELECTRICAL.search(value) for value in evidence),
            any(ELECTRICAL_CERT.search(value) for value in typed),
            any(NONSPARKING.search(value) for value in evidence))


class StructuredToolDrive:
    def __init__(self, catalog):
        self.guard = ExplicitReview()
        self.index = defaultdict(set)
        for path in catalog.leaves:
            if path.startswith((BITS, SETS, NONSPARKING_SOCKETS, *SOCKETS.values())):
                self.index[normalized_name(catalog.nodes[path]["nl-NL"]).replace(",", "")].add(path)

    def choose(self, product):
        if product.reason or self.guard.choose(product):
            return None
        fields = defaultdict(list)
        for segment in product.evidence.split(" | "):
            name, separator, value = segment.partition(": ")
            if separator:
                fields[normalized_name(name)].append(normalized_name(value))
        sold = field_values(fields, TITLE_FIELDS | DESCRIPTION_FIELDS)
        if any(SPECIAL.search(value) for value in sold):
            return None
        mounts = drive_sizes(field_values(fields, MOUNT_FIELDS))
        if len(mounts) > 1:
            return None
        mount = next(iter(mounts), None)
        if any(SET.search(value) for value in sold):
            title = f'Schroevendraaierdopsleutelset {mount}"' if mount and any(
                SCREWDRIVER_SOCKET.search(value) for value in sold) else None
        else:
            profile_fields = field_values(fields, PROFILE_FIELDS)
            specification = field_values(fields, {"specification 1"})
            if fields["tool connection size"]:
                profile_fields.extend(match.group(1) for value in specification
                                      for match in ENGLISH_PROFILE.finditer(value))
            typed_profiles = working_profiles(profile_fields)
            sold_profiles = working_profiles(sold)
            if len(typed_profiles) != 1 or sold_profiles and sold_profiles != typed_profiles:
                return None
            profile, = typed_profiles
            if any(SOCKET.search(value) for value in sold):
                if any(SCREWDRIVER_SOCKET.search(value) for value in sold):
                    title = self.screwdriver_socket_title(sold, fields, mount, profile, specification)
                else:
                    title = self.socket_title(sold, fields, mount, profile, specification)
            elif any(BIT.search(value) for value in sold):
                title = self.bit_title(fields, mount, sold, profile)
            else:
                return None
        matches = self.index.get(normalized_name(title).replace(",", ""), ()) if title else ()
        return next(iter(matches)) if len(matches) == 1 else None

    @staticmethod
    def bit_title(fields, mount, sold, profile):
        if profile not in BIT_LABELS or mount not in {None, "1/4", "5/16"}:
            return None
        if any(ELECTRICAL.search(value) or PIERCED_BIT.search(value) for value in sold):
            return None
        if any(value in {"oui", "yes", "ja", "true"} for value in
               field_values(fields, {"avec trou", "met gat", "with hole", "double face", "double ended"})):
            return None
        if "5/16" in drive_sizes(sold) and mount != "5/16":
            return None
        prefix = 'Bit 5/16"' if mount == "5/16" else "Bit"
        return f"{prefix} {BIT_LABELS[profile]}"

    @staticmethod
    def screwdriver_socket_title(sold, fields, mount, profile, specification):
        if not mount or profile != "torx":
            return None
        electrical, certified, nonsparking = socket_safety(sold, fields, specification)
        if nonsparking or electrical and not certified:
            return None
        suffix = " VDE" if electrical else ""
        return f'Schroevendraaierdopsleutel {mount}" torx{suffix}'

    @staticmethod
    def socket_title(sold, fields, mount, profile, specification):
        if not mount or profile not in SOCKET_LABELS:
            return None
        impact = any(IMPACT.search(value) for value in sold)
        prefix = "Slagdopsleutel" if impact else "Dopsleutel"
        electrical, certified, nonsparking = socket_safety(sold, fields, specification)
        if any(PIPE_SOCKET.search(value) for value in sold):
            return None
        if any(SPARK_PLUG.search(value) for value in sold):
            if impact or electrical or nonsparking or profile != "hex":
                return None
            return f'Bougiedopsleutel {mount}"'
        if any(CENTERING_PLATE.search(value) for value in sold):
            if electrical or nonsparking or not any(CENTERING_PLATE.search(value) for value in specification):
                return None
            return "Dopsleutel speciale uitvoering"
        if electrical:
            if impact or nonsparking or profile == "external torx" or not certified:
                return None
            return f'{prefix} {mount}" {SOCKET_LABELS[profile]} VDE'
        if profile == "external torx":
            if nonsparking:
                return None
            variant = "torx extern" if impact else "uitwendig torx"
            return f'{prefix} {mount}" {variant}'
        working_sizes = field_values(fields, WORK_SIZE_FIELDS)
        if any(METRIC_SIZE.search(value) for value in working_sizes):
            units = "metrisch"
        elif any(IMPERIAL_SIZE.search(value) for value in working_sizes) or drive_sizes(working_sizes):
            units = "duim (inch)"
        elif any(METRIC_SIZE.search(value) for value in sold):
            units = "metrisch"
        else:
            return None
        if nonsparking:
            materials = field_values(fields, MATERIAL_FIELDS)
            if impact or any(FERROUS.search(value) for value in materials) or not any(
                NONFERROUS.search(value) for value in materials
            ):
                return None
            return f'Dopsleutel {mount}" {units}'
        lengths = detected([*sold, *field_values(fields, LENGTH_FIELDS)], LENGTH)
        if len(lengths) > 1:
            return None
        shape = SOCKET_LABELS[profile]
        if "long" in lengths:
            shape += " lang"
        suffix = " diep" if "deep" in lengths else ""
        return f'{prefix} {mount}" {shape} {units}{suffix}'
