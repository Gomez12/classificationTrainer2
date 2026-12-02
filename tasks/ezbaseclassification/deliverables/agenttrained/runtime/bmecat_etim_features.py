"""Resolve explicitly versioned ETIM attributes in BMEcat source articles."""

from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
import re
from zipfile import ZipFile

from defusedxml.ElementTree import iterparse

from .downloaded_supplier import name, text


VERSION = re.compile(r"ETIM[-\s]+(\d+)(?:\.0)?", re.I)
DECIMAL = re.compile(r"[+-]?\d+(?:[.,]\d+)?")
ARCHIVE_LIMIT = 128 * 1024 * 1024


def children(element, tag):
    return [node for node in element if name(node) == tag]


def child(element, tag):
    values = children(element, tag)
    return values[0] if len(values) == 1 else None


def field(element, tag):
    value = child(element, tag)
    return text(value) if value is not None else ""


def english(element, slot):
    translations = child(element, "TRANSLATIONS")
    if translations is None:
        return ""
    for value in children(translations, "TRANSLATION"):
        language = value.get("language", "").casefold().split("-", 1)[0]
        if language == "en" and (content := field(value, slot)):
            return content
    return ""


@dataclass(frozen=True)
class EtimAttribute:
    feature_code: str
    label: str
    value: str
    unit: str
    locale: str


@dataclass(frozen=True)
class ClassFeature:
    unit: str
    enum_values: frozenset[str]


class EtimFeatureCatalog:
    def __init__(self, archive: Path, release: int):
        self.release = release
        self.features = {}
        self.values = {}
        self.units = {}
        self.membership = {}
        with ZipFile(archive) as source:
            members = [entry for entry in source.infolist() if entry.filename.casefold().endswith(".xml")]
            if len(members) != 1 or members[0].file_size > ARCHIVE_LIMIT or members[0].flag_bits & 1:
                raise ValueError("Expected one unencrypted bounded ETIM IXF member")
            with source.open(members[0]) as contents:
                self.read(contents)

    def read(self, stream):
        stack = []
        publication = ""
        for event, element in iterparse(stream, events=("start", "end"), forbid_dtd=True):
            if event == "start":
                stack.append(element)
                continue
            scope = tuple(name(node) for node in stack)
            if scope == ("IXF", "HEADER", "PUBLICATION"):
                publication = field(element, "NUMBER")
            if len(scope) == 3 and scope[0] == "IXF":
                self.register(scope[1:], element)
                stack[-2].remove(element)
                element.clear()
            stack.pop()
        if publication != str(self.release) or not all((self.features, self.values, self.units, self.membership)):
            raise ValueError("Unexpected ETIM release or missing IXF reference dictionaries")

    def register(self, scope, item):
        code = field(item, "CODE")
        if not code:
            return
        if scope == ("FEATURES", "FEATURE"):
            label = english(item, "DESCRIPTION")
            if label:
                self.features[code] = (field(item, "TYPE"), label)
        elif scope == ("VALUES", "VALUE"):
            if label := english(item, "DESCRIPTION"):
                self.values[code] = label
        elif scope == ("UNITS", "UNIT"):
            if unit := english(item, "ABBREVIATION"):
                self.units[code] = unit
        elif scope == ("CLASSES", "CLASS"):
            features = child(item, "FEATURES")
            if features is None:
                return
            bindings = {}
            for binding in children(features, "FEATURE"):
                code_feature = field(binding, "FEATURECODE")
                values = child(binding, "VALUES")
                allowed = frozenset(field(entry, "VALUECODE") for entry in children(values, "VALUE")) if values is not None else frozenset()
                if code_feature:
                    bindings[code_feature] = ClassFeature(field(binding, "UNITCODE"), allowed)
            self.membership[code] = bindings

    def attribute(self, class_code, feature):
        code = field(feature, "FNAME")
        values = [text(value) for value in children(feature, "FVALUE")]
        binding = self.membership.get(class_code, {}).get(code)
        concept = self.features.get(code)
        if not binding or not concept or not values or any(not value or value == "-" for value in values):
            return None
        kind, label = concept
        unit = self.units.get(binding.unit, "")
        reported_unit = field(feature, "FUNIT")
        if (binding.unit and not unit) or (reported_unit and reported_unit not in {binding.unit, unit}):
            return None
        if kind == "Alphanumeric" and all(value in binding.enum_values and value in self.values for value in values):
            rendered = ", ".join(dict.fromkeys(self.values[value] for value in values))
        elif kind == "Logical" and len(values) == 1 and values[0].casefold() in {"true", "false"}:
            rendered = "yes" if values[0].casefold() == "true" else "no"
        elif kind in {"Numeric", "Range"} and all(DECIMAL.fullmatch(value) for value in values):
            normalized = [value.replace(",", ".") for value in values]
            if kind == "Numeric" and len(normalized) == 1:
                rendered = normalized[0]
            elif kind == "Range" and len(normalized) == 2 and Decimal(normalized[0]) <= Decimal(normalized[1]):
                rendered = " to ".join(normalized)
            else:
                return None
        else:
            return None
        return EtimAttribute(code, label, rendered, unit, "en")


def etim_attributes(article, catalogs):
    """Keep only values supported by the article's declared ETIM class and release."""
    attributes, conflicting = {}, set()
    for section in children(article, "PRODUCT_FEATURES") + children(article, "ARTICLE_FEATURES"):
        match = VERSION.fullmatch(field(section, "REFERENCE_FEATURE_SYSTEM_NAME"))
        catalog = catalogs.get(int(match[1])) if match else None
        if catalog is None:
            continue
        class_code = field(section, "REFERENCE_FEATURE_GROUP_ID")
        for feature in children(section, "FEATURE"):
            if resolved := catalog.attribute(class_code, feature):
                previous = attributes.setdefault(resolved.feature_code, resolved)
                if previous != resolved:
                    conflicting.add(resolved.feature_code)
    return tuple(value for code, value in attributes.items() if code not in conflicting)
