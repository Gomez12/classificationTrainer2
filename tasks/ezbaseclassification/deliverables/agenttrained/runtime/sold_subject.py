"""Distinguish a supplier's sold subject from a referenced host or sign content."""

import re

from runtime.product_names import DESCRIPTION_FIELDS, TITLE_FIELDS

from .catalog_evidence import literal


ROLE_LABELS = {
    "bearing": ("bearing", "lager", "roulement"),
    "blade": ("blade", "mes", "zaagblad", "lame", "sägeblatt", "messer"),
    "bracket": ("bracket", "montagebeugel", "steun", "winkel", "support"),
    "cover": ("cover", "afdekking", "afdekkap", "capot", "abdeckung"),
    "filter": ("filter", "filtre"),
    "handle": ("handle", "grip", "handvat", "steel", "poignée", "manche", "griff", "stiel"),
    "hinge": ("hinge", "scharnier", "charnière"),
    "insert": ("insert", "inzetstuk", "inzet", "einsatz"),
    "lever": ("lever", "hendel", "levier", "hebel"),
    "marker": ("marker", "label", "pictogram", "pictogramme", "sticker", "sign",
               "markering", "leidingmerker", "etiket", "etikett", "schild", "signalétique"),
    "nozzle": ("nozzle", "spuitmond", "mengtuit", "buse", "düse"),
    "shaft": ("shaft", "axle", "as", "axe", "welle", "achse"),
    "siphon": ("siphon", "drain trap", "sifon", "geruchsverschluss"),
    "spring": ("spring", "veer", "ressort", "feder"),
}

ROLE_BY_LABEL = {label: role for role, labels in ROLE_LABELS.items() for label in labels}
PREPOSITION = r"(?:d['’]\s*|(?:for|of|pour|de|du|des|voor|van|für|fur|von|zu)\s+)"
REFERENCE_START = re.compile(r"^[a-z]*[0-9]+[\w./-]*\s*[-–:]\s*", re.I)
PREFIX = "|".join(re.escape(label) for label in sorted(ROLE_BY_LABEL, key=lambda label: (-len(label), label)))
SUBJECT_AND_HOST = re.compile(rf"^(?P<role>{PREFIX})\b(?:\s+set)?\s+{PREPOSITION}(?P<host>.+)", re.I)
MARKERS = "|".join(ROLE_LABELS["marker"])
SUBJECT_AND_MARKER = re.compile(rf"^(?P<role>{MARKERS})\s+(?P<host>.+)", re.I)
SPEC_FIELDS = re.compile(r"specification(?:header|\s+[0-9]+)?", re.I)
SPEC_SENTENCE_END = re.compile(r"[.!?;](?=\s|$)")
COMPOUND_SEPARATOR = re.compile(r"[-‐‑–]")
COMPATIBILITY_PHRASES = re.compile(
    r"\b(?:fits|compatible with|designed for use with|geschikt voor|te gebruiken met|past op|"
    r"kompatibel mit|geeignet für|passend für|adapté à|adaptée à|compatible avec|convient pour)\b"
    r"|[,;]\s*(?:voor|v\.|pour|for|für)\s+",
    re.IGNORECASE,
)
MATERIAL_FIELDS = {"materiaal", "material", "matière", "materiel", "werkstoff", "material/kwaliteit"}
ADHESIVE_MARKER = re.compile(
    r"\b(?:vinyl sticker|adhesive label|adhesive film|zelfklevende? (?:folie|etiket)|"
    r"autocollant|selbstklebend(?:e|er|es) (?:folie|aufkleber))\b"
)

FEATURES = (
    "contrary_host_subject",
    "contrary_marker_subject",
    "host_subject_in_more_than_one_field",
    "selected_leaf_has_explicit_sold_role",
)


def related_parts(evidence):
    """Find a subordinate term only after a concise named sold role."""
    for field in evidence.split(" | "):
        key, sep, value = field.partition(": ")
        key = literal(key).removeprefix("product property ")
        if not sep or not value:
            continue
        specification = SPEC_FIELDS.fullmatch(key)
        if key not in TITLE_FIELDS | DESCRIPTION_FIELDS and not specification:
            continue
        title = REFERENCE_START.sub("", literal(value))
        if specification:
            title = SPEC_SENTENCE_END.split(title, maxsplit=1)[0]
        match = SUBJECT_AND_HOST.match(title) or SUBJECT_AND_MARKER.match(title)
        if match:
            yield key, ROLE_BY_LABEL[match["role"]], match["host"]


def adhesive_marker_material(evidence):
    for field in evidence.split(" | "):
        key, sep, value = field.partition(": ")
        if sep and literal(key).removeprefix("product property ") in MATERIAL_FIELDS:
            if ADHESIVE_MARKER.search(literal(value)):
                return True
    return False


def product_captions(evidence):
    for field in evidence.split(" | "):
        key, separator, value = field.partition(": ")
        if not separator:
            value = key
        elif literal(key).removeprefix("product property ") not in TITLE_FIELDS | DESCRIPTION_FIELDS:
            continue
        yield COMPATIBILITY_PHRASES.split(value, maxsplit=1)[0]


class SoldSubjectEvidence:
    def __init__(self, catalog, words):
        self.catalog = catalog
        self.words = words
        self.role_terms = {role: {self.caption_text(label) for label in labels} for role, labels in ROLE_LABELS.items()}

    def caption_text(self, value):
        return " ".join(self.words(COMPOUND_SEPARATOR.sub(" ", value)))

    def any_subphrase(self, parts, captions):
        normalized = [f" {self.caption_text(value)} " for value in parts]
        return any(caption and f" {caption} " in value for value in normalized for caption in captions)

    def measure(self, original, recovered, leaf):
        references = list(related_parts(original))
        if not references:
            return (0.0,) * len(FEATURES)
        captions = {self.caption_text(label) for label in self.catalog.nodes[leaf].values()}
        roles = [(field, role) for field, role, host in references
                 if self.any_subphrase((host,), captions)]
        if not roles:
            return (0.0,) * len(FEATURES)
        product_starts = [self.caption_text(REFERENCE_START.sub("", value)) + " "
                          for value in product_captions(recovered)]
        independently_selected = any(start.startswith(caption + " ")
                                     for caption in captions if caption for start in product_starts)
        matched_roles = {role for _, role in roles}
        names_role = any(any(f" {term} " in f" {caption} " for caption in captions)
                         for role in matched_roles for term in self.role_terms[role] if term)
        if names_role:
            return 0.0, 0.0, 0.0, float(names_role)
        if independently_selected:
            roles = [(field, role) for field, role in roles
                     if role == "marker" and adhesive_marker_material(original)]
            matched_roles = {role for _, role in roles}
        return (float(bool(matched_roles - {"marker"})), float("marker" in matched_roles),
                float(len({field for field, _ in roles}) > 1), 0.0)

    def contradicts(self, original, recovered, leaf):
        referenced_host, depicted_subject, *_ = self.measure(original, recovered, leaf)
        return bool(referenced_host or depicted_subject)
