"""Extract product evidence from local files without treating embedded labels as truth."""

import csv
from dataclasses import dataclass
from datetime import date, datetime, time
from io import StringIO
import json
from pathlib import Path
import re
from zipfile import BadZipFile

from defusedxml import ElementTree
from defusedxml.common import DefusedXmlException
from openpyxl.utils.exceptions import InvalidFileException

from .archives import MAX_FILE, checked_zip, spreadsheet


PRODUCT_KEYS = {
    "productid", "productidentifier", "articleid", "artikelid", "itemid", "sku", "itemnumber",
    "articlenumber", "artikelnummer", "productnummer", "productcode", "articlecode", "artikelcode",
    "itemcode", "itemno", "partnumber", "partno", "ean", "gtin", "cataloguenumber",
    "mfrpartnumber", "bestellnummer", "referenz", "reference", "refarticle", "stockcode",
    "supplieritemnumber", "leveranciersartikelnummer", "ordernummer", "id",
}
SUPPLIER_KEYS = {"supplierid", "leverancierid", "vendorid", "lieferantid", "fournisseurid"}
LANGUAGE_KEYS = {"language", "locale", "lang", "taal", "contentlanguage", "xmllang"}
COLLECTION_KEYS = {"products", "product", "items", "item", "articles", "article", "records", "rows",
                   "artikelen", "artikel", "productslist", "data", "articleitems"}
LANGUAGE_TAG = re.compile(r"[A-Za-z]{2,8}(?:-[A-Za-z0-9]{1,8})*\Z")
FIELD = re.compile(r"(?m)^\s*([\w .-]{1,45}?)\s*[:=]\s*(\S.*)$")
MAX_RECORDS = 100_000


@dataclass(frozen=True)
class Product:
    source: str
    location: str
    product_id: str | None
    supplier_id: str | None
    evidence: str
    language: str
    reason: str | None = None


def key(value):
    return re.sub(r"[^a-z0-9]", "", str(value).casefold())


def identifier(value):
    if isinstance(value, (str, int)) and not isinstance(value, bool):
        result = str(value).strip()
        if result and len(result) <= 240:
            return result
    return None


def own_value(record, aliases):
    candidates = [
        (key(field), identifier(value))
        for field, value in record.items() if key(field) in aliases and identifier(value) is not None
    ]
    specific = [value for label, value in candidates if label != "id"]
    # UPC and GTIN often coexist with the supplier's item number.
    best = [value for label, value in candidates if label not in {"id", "ean", "gtin"}]
    values = best or specific or [value for _, value in candidates]
    return values[0] if values else None


def language_of(text, declared=None):
    if declared and LANGUAGE_TAG.fullmatch(declared):
        parts = declared.split("-")
        return "-".join([parts[0].lower(), *(
            part.upper() if len(part) == 2 and part.isalpha() else
            part.title() if len(part) == 4 and part.isalpha() else part.lower() for part in parts[1:]
        )])
    words = set(re.findall(r"[^\W\d_]+", text.casefold()))
    profiles = {
        "nl": "voor met zonder geschikt schroef moer hamer stalen staal maat lengte snelle",
        "en": "for with without suitable screw bolt nut hammer steel length cordless",
        "de": "für mit ohne geeignet schraube mutter hammer stahl länge aus und",
        "fr": "pour avec sans adapté vis écrou marteau acier longueur foret",
    }
    scores = sorted(((len(words & set(tokens.split())), tag) for tag, tokens in profiles.items()), reverse=True)
    return scores[0][1] if scores[0][0] >= 2 and scores[0][0] > scores[1][0] else "und"


def normalized(record, source, location, supplier=None):
    if not isinstance(record, dict):
        return Product(source, location, None, supplier, "", "und", "unsupported_record")
    product_id = own_value(record, PRODUCT_KEYS)
    supplier = own_value(record, SUPPLIER_KEYS) or supplier
    declared = own_value(record, LANGUAGE_KEYS)
    evidence = []

    def visit(value, label="", depth=0):
        if depth > 12 or len(evidence) >= 75:
            return
        if isinstance(value, dict):
            for field, child in value.items():
                name = key(field)
                if (name in PRODUCT_KEYS | SUPPLIER_KEYS | LANGUAGE_KEYS or "classific" in name
                        or "classifiz" in name or name in {"categoryid", "taxonomyid"}):
                    continue
                visit(child, str(field), depth + 1)
        elif isinstance(value, list):
            for child in value:
                visit(child, label, depth + 1)
        elif isinstance(value, (str, int, float, date, datetime, time)) and not isinstance(value, bool):
            words = " ".join(str(value).split())[:480]
            if words:
                evidence.append((label[:80], words))

    visit(record)
    text = " | ".join(f"{label}: {value}" if label else value for label, value in evidence)[:1800]
    language = language_of(" ".join(value for _, value in evidence), declared)
    reason = None if product_id else "missing_product_id"
    return Product(source, location, product_id, supplier, text, language, reason)


def records(value, source, location="$", supplier=None, depth=0):
    if depth > 30:
        raise ValueError("Product nesting exceeds limit")
    if isinstance(value, list):
        for index, row in enumerate(value):
            yield from records(row, source, f"{location}[{index}]", supplier, depth + 1)
        return
    if isinstance(value, dict):
        supplier = own_value(value, SUPPLIER_KEYS) or supplier
        children = [(field, child) for field, child in value.items() if key(field) in COLLECTION_KEYS
                    and isinstance(child, (dict, list))]
        if not children and not own_value(value, PRODUCT_KEYS):
            children = [
                (field, child) for field, child in value.items()
                if isinstance(child, list) and any(isinstance(item, dict) and own_value(item, PRODUCT_KEYS) for item in child)
                or isinstance(child, dict) and own_value(child, PRODUCT_KEYS)
            ]
            if not children and len(value) == 1:
                field, child = next(iter(value.items()))
                if isinstance(child, (dict, list)):
                    children = [(field, child)]
        if children:
            for field, child in children:
                yield from records(child, source, f"{location}[{json.dumps(field)}]", supplier, depth + 1)
            return
    yield normalized(value, source, location, supplier)


def tabular(rows, source, prefix):
    rows = iter(rows)
    headers = next(rows, ())
    names = [str(value).strip() if value is not None else f"column_{index + 1}"
             for index, value in enumerate(headers)]
    if len(set(names)) != len(names):
        raise ValueError("Duplicate column headings")
    for row_number, row in enumerate(rows, 2):
        if any(value not in ("", None) for value in row):
            fields = {names[index] if index < len(names) else f"extra_{index + 1}": value
                      for index, value in enumerate(row)}
            yield normalized(fields, source, f"{prefix}{row_number}")


def xml_value(element):
    def local(name):
        return name.rsplit("}", 1)[-1]
    if not len(element) and not element.attrib:
        return (element.text or "").strip()
    fields = {local(name): value for name, value in element.attrib.items()}
    for child in element:
        label = local(child.tag)
        value = xml_value(child)
        if label in fields:
            existing = fields[label]
            fields[label] = (existing if isinstance(existing, list) else [existing]) + [value]
        else:
            fields[label] = value
    if element.text and element.text.strip():
        fields["text"] = element.text.strip()
    return fields


def text_records(text, source):
    matches = list(FIELD.finditer(text))
    starts = [match.start() for match in matches if key(match[1]) in PRODUCT_KEYS]
    if not starts:
        starts = [0]
    for index, start in enumerate(starts):
        end = starts[index + 1] if index + 1 < len(starts) else len(text)
        if index == 0:
            start = 0
        block = text[start:end]
        fields = {match[1]: match[2] for match in FIELD.finditer(block)}
        leftover = FIELD.sub("", block).strip()
        if leftover:
            fields["text"] = leftover
        yield normalized(fields, source, f"line:{text.count(chr(10), 0, start) + 1}")


def parse(raw, source, suffix, inside_archive=False):
    if len(raw) > MAX_FILE:
        raise ValueError("Input file exceeds size limit")
    if suffix == ".zip":
        if inside_archive:
            raise ValueError("Nested ZIP files are unsupported")
        with checked_zip(raw) as archive:
            for member in archive.infolist():
                if not member.is_dir():
                    location = f"{source}!{member.filename}"
                    member_raw = archive.read(member)
                    yield from safe_parse(member_raw, location, Path(member.filename).suffix.lower(), True)
        return
    if suffix == ".xlsx":
        for sheet, rows in spreadsheet(raw):
            yield from tabular(rows, source, f"{sheet}:")
        return
    if suffix == ".xml":
        root = ElementTree.fromstring(raw)
        yield from records(xml_value(root), source, root.tag)
        return
    text = raw.decode("utf-8-sig")
    if suffix in {"", ".txt"}:
        leading = text.lstrip()[:1]
        suffix = {"{": ".json", "[": ".json", "<": ".xml"}.get(leading, suffix) if suffix == "" else suffix
        if suffix == ".xml":
            yield from parse(raw, source, suffix, inside_archive)
            return
    if suffix == ".json":
        yield from records(json.loads(text), source)
    elif suffix in {".jsonl", ".ndjson"}:
        for line, entry in enumerate(text.splitlines(), 1):
            if not entry.strip():
                continue
            try:
                value = json.loads(entry)
            except ValueError:
                yield Product(source, f"line:{line}", None, None, "", "und", "malformed_record")
                continue
            yield from records(value, source, f"line:{line}")
    elif suffix in {".csv", ".tsv"}:
        delimiter = "\t" if suffix == ".tsv" else ","
        if suffix == ".csv":
            sample = text[:4096]
            try:
                delimiter = csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
            except csv.Error:
                pass
        yield from tabular(csv.reader(StringIO(text, newline=""), delimiter=delimiter, strict=True), source, "row:")
    elif suffix in {".txt", ""}:
        yield from text_records(text, source)
    else:
        yield Product(source, "$", None, None, "", "und", "unsupported_format")


def safe_parse(raw, source, suffix, inside_archive=False):
    found = False
    try:
        for index, product in enumerate(parse(raw, source, suffix, inside_archive)):
            if index >= MAX_RECORDS:
                yield Product(source, "$", None, None, "", "und", "record_limit_exceeded")
                return
            found = True
            yield product
    except (ValueError, OSError, KeyError, IndexError, TypeError, RecursionError, BadZipFile, csv.Error,
            ElementTree.ParseError, DefusedXmlException, InvalidFileException):
        yield Product(source, "$", None, None, "", "und", "malformed_or_unsafe_input")
        return
    if not found:
        yield Product(source, "$", None, None, "", "und", "no_product_records")
