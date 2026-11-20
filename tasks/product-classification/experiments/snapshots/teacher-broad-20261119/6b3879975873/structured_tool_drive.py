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
                     r"avec trou|met gat|tamper[- ]proof|vde|surface drive|whitworth|isol[ée]\w*|"
                     r"socket head (?:cap )?screws?|vis à six pans creux)\b", re.I)
DISTINCT_PROFILE = {
    "pozidriv": r"\b(?:pozidriv|pz[ -]?\d{1,2})\b",
    "phillips": r"\b(?:phillips|ph[ -]?\d{1,2})\b",
    "external torx": r"\b(?:uitwendig torx|(?:e[- ]?torx|torx[- ]?e)|torx externe|external torx|außen torx)\b",
    "torx": r"\b(?:torx|t(?:x)?[- ]?\d{1,2})\b",
    "hex": r"\b(?:zeskant|6[- ]?kant|6 pans|six pans|hex(?:agon(?:al)?)?|six[- ]point|sechskant)\b",
    "twelve point": r"\b(?:twaalfkant|12[- ]?kant|12 pans|douze pans|twelve[- ]point|zwölfkant)\b",
    "slotted": r"\b(?:zaagsnede|à fente|slotted|schlitz)\b",
}
PROFILES = {key: re.compile(pattern, re.I) for key, pattern in DISTINCT_PROFILE.items()}
DRIVE_MEASURE = re.compile(r"\b(1/4|3/8|1/2|3/4|5/16|1 1/2|1)\s*(?:[\"″]|''|inch|duim|po\b|$)", re.I)
LENGTH = {
    "long": re.compile(r"\b(?:lang(?:e)?|long(?:ue|ues)?|extra[- ]long|xl|extra longue)\b", re.I),
    "deep": re.compile(r"\b(?:diep|profond(?:e)?|deep(?:[- ]well)?|tief)\b", re.I),
}
METRIC_SIZE = re.compile(r"\b(?:metrisch\w*|métrique\w*|metric|\d+(?:[.,]\d+)?\s*mm)\b", re.I)
PROFILE_FIELDS = {"profil", "profil 1", "profile", "point profile", "tip type", "drive profile", "profiel",
                  "aandrijvingstype", "systeem", "système d'aération", "profilart", "torx", "kopfprofil"}
MOUNT_FIELDS = {"carré d'entraînement", "carré d’entraînement", "square drive", "drive size", "drive square",
                "aansluiting", "diamètre de raccordement", "inch square drive", "aansturing", "antriebsvierkant",
                "embase d'entraînement, carrée [inch]", "embase d’entraînement, carrée [inch]"}
WORK_SIZE_FIELDS = {"ouverture de clé", "taille de clé 1", "wrench size", "socket size", "schlüsselweite",
                    "sleutelwijdte", "profil 2", "size system", "unit system"}
LENGTH_FIELDS = {"désignation des longueurs", "length type", "length designation", "uitvoering lengte", "längenausführung"}
SETS = "10838/11204/11306/"
SOCKETS = {"socket": "10838/11204/11208/", "impact": "10838/11204/11447/"}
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


class StructuredToolDrive:
    def __init__(self, catalog):
        self.guard = ExplicitReview()
        self.index = defaultdict(set)
        for path in catalog.leaves:
            if path.startswith((BITS, SETS, *SOCKETS.values())):
                self.index[normalized_name(catalog.nodes[path]["nl-NL"])].add(path)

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
            typed_profiles = working_profiles(profile_fields)
            sold_profiles = working_profiles(sold)
            if len(typed_profiles) != 1 or sold_profiles and sold_profiles != typed_profiles:
                return None
            profile, = typed_profiles
            if any(SOCKET.search(value) for value in sold):
                if any(SCREWDRIVER_SOCKET.search(value) for value in sold):
                    return None
                title = self.socket_title(sold, fields, mount, profile)
            elif any(BIT.search(value) for value in sold):
                title = self.bit_title(fields, mount, sold, profile)
            else:
                return None
        matches = self.index.get(normalized_name(title), ()) if title else ()
        return next(iter(matches)) if len(matches) == 1 else None

    @staticmethod
    def bit_title(fields, mount, sold, profile):
        if profile not in BIT_LABELS or mount not in {None, "1/4", "5/16"}:
            return None
        if any(value in {"oui", "yes", "ja", "true"} for value in
               field_values(fields, {"avec trou", "met gat", "with hole", "double face", "double ended"})):
            return None
        if "5/16" in drive_sizes(sold) and mount != "5/16":
            return None
        prefix = 'Bit 5/16"' if mount == "5/16" else "Bit"
        return f"{prefix} {BIT_LABELS[profile]}"

    @staticmethod
    def socket_title(sold, fields, mount, profile):
        if not mount or profile not in SOCKET_LABELS:
            return None
        impact = any(IMPACT.search(value) for value in sold)
        prefix = "Slagdopsleutel" if impact else "Dopsleutel"
        if profile == "external torx":
            variant = "torx extern" if impact else "uitwendig torx"
            return f'{prefix} {mount}" {variant}'
        working_sizes = field_values(fields, WORK_SIZE_FIELDS)
        if any(METRIC_SIZE.search(value) for value in working_sizes):
            units = "metrisch"
        elif drive_sizes(working_sizes):
            units = "duim (inch)"
        elif any(METRIC_SIZE.search(value) for value in sold):
            units = "metrisch"
        else:
            return None
        lengths = detected([*sold, *field_values(fields, LENGTH_FIELDS)], LENGTH)
        if len(lengths) > 1:
            return None
        shape = SOCKET_LABELS[profile]
        if "long" in lengths:
            shape += " lang"
        suffix = " diep" if "deep" in lengths else ""
        return f'{prefix} {mount}" {shape} {units}{suffix}'
