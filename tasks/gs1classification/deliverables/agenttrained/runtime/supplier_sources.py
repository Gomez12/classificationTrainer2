"""Deterministic readers for the supplied GS1 supplier export formats.

The Webshop and table adapters derive from the repository ETIM source reader.
"""


import csv
from hashlib import sha256
from io import BufferedReader, TextIOWrapper
from pathlib import PurePosixPath
import re
from zipfile import ZipFile

from defusedxml.ElementTree import iterparse
from trade_fields import UNITS


PROPERTY_NUMBER = re.compile(r"[0-9]{1,7}(?:[.,][0-9]{1,4})?")


def tag(node):
    return node.tag.rsplit("}", 1)[-1]


def text(node):
    return " ".join(" ".join(node.itertext()).split())


def walk_records(stream, record_tags, metadata):
    stack = []
    active = 0
    for event, node in iterparse(stream, events=("start", "end"), forbid_dtd=True):
        name = tag(node)
        if event == "start":
            if not stack:
                metadata["root"] = name
                metadata["language"] = node.get("language", "")
            stack.append(node)
            if not active and name in record_tags:
                active = len(stack)
            continue
        parent = stack[-2] if len(stack) > 1 else None
        if len(stack) == active:
            yield node
            active = 0
        if not active:
            if parent is not None:
                parent.remove(node)
        stack.pop()


def child_text(node, name):
    return node.findtext("{*}" + name, "").strip()


LANGUAGES = {"deu": "de", "ger": "de", "eng": "en", "dut": "nl", "nld": "nl",
             "fra": "fr", "fre": "fr", "1043": "nl", "1033": "en", "1036": "fr", "9": "en", "12": "fr"}


def language(value):
    value = value.lower().split("-")[0]
    return LANGUAGES.get(value, value)


def archive_members(bundle):
    for item in bundle.infolist():
        name = PurePosixPath(item.filename)
        if not item.is_dir() and "__MACOSX" not in name.parts and name.suffix.lower() in {".xml", ".txt", ".tsv", ".csv"}:
            yield item


def webshop_rows(stream, source, metadata):
    """Read article groups together with their property headers and group evidence."""
    ordinal = 0
    for group in walk_records(stream, {"ArticleGroup", "ProductGroup"}, metadata):
        old = tag(group) == "ProductGroup"
        supplier = group.find("{*}Supplier")
        supplier_id = (supplier.get("name") or supplier.get("gln") or text(supplier)) if supplier is not None else None
        group_id = group.get("id") or group.get("ID") or ""
        headlines = ("ProductName", "Spec", "Brand") if old else ("Name", "Specifications", "Brand")
        group_evidence = [text(node) for field in headlines if (node := group.find("{*}" + field)) is not None]
        headers = {}
        for node in group.iter():
            if node.get("headerId") and tag(node) == "ArticleTableHeader":
                headers[node.get("headerId")] = child_text(node, "Name")
            if old and tag(node) == "Header" and node.get("ID"):
                headers[node.get("ID")] = text(node)
        paths = ".//{*}ProductDetail" if old else "{*}Articles/{*}Article"
        for node in group.findall(paths):
            ordinal += 1
            ident = child_text(node, "ProductNumber" if old else "ArticleNumber")
            if not ident:
                yield {"source": source, "ordinal": ordinal, "product_id": None}
                continue
            evidence = [child_text(node, "ProductDescription" if old else "Description"), *group_evidence]
            quantity_evidence = evidence.copy()
            has_quantity_units = False
            for prop in node.iter():
                key = prop.get("header") if tag(prop) == "Property" else prop.get("ID") if old and tag(prop) == "Value" else None
                if key in headers and headers[key]:
                    value = text(prop) if old else child_text(prop, "Value")
                    if value:
                        field = f"{headers[key]}: {value}"
                        evidence.append(field)
                        unit = prop.get("unit", "").strip()
                        if unit.casefold() in UNITS and PROPERTY_NUMBER.fullmatch(value):
                            field = f"{field} {unit}"
                            has_quantity_units = True
                        quantity_evidence.append(field)
            gtin_field = "ProductGTIN" if old else "ArticleGtin"
            gtin = child_text(node, gtin_field)
            description_field = "ProductDescription" if old else "Description"
            explicit = {
                code: [{"value": value, "source_field": field, "evidence_excerpt": value}]
                for code, field, value in (
                    ("3517", description_field, child_text(node, description_field)),
                    ("3541", "Brand", child_text(group, "Brand")),
                ) if value
            }
            locale = language(metadata.get("language", ""))
            if "3517" in explicit and locale:
                explicit["3517"][0]["language_code"] = locale
            group_evidence_key = sha256(f"{supplier_id}|{group_id}".encode()).hexdigest()[:20]
            row = {"source": source, "ordinal": ordinal, "product_id": ident, "supplier_id": supplier_id,
                   "manufacturer": supplier_id or "", "gtin": gtin, "group_id": group_evidence_key,
                   "gtin_source_field": gtin_field, "explicit_fields": explicit,
                   "evidence": {locale: " | ".join(dict.fromkeys(filter(None, evidence)))[:1800]},
                   "annotations": []}
            if has_quantity_units:
                row["quantity_evidence"] = " | ".join(dict.fromkeys(filter(None, quantity_evidence)))[:1800]
            yield row


TABLE_IDS = ("supplierarticlenumber", "supplieraid", "supplierpid", "artikelnummer",
             "articlenumber", "articleid", "articleno", "productid", "ordercode", "bestellnummer",
             "artikelnr", "artikelnummerarticleno", "modelidentifier")


TABLE_TEXT = {"description", "descriptionshort", "descriptionlong", "name", "articlename", "productname",
              "artikelbezeichnung", "kurztext", "langtext", "type", "brand", "specificationheader",
              "specificationfooter", "hersteller", "bezeichnung", "specification", "kurztext1", "langtext1",
              "artikelbezeichnung1", "articlename1", "productnaam", "proname", "shorttext1", "longtext1"}


def header_key(value):
    return "".join(char.casefold() for char in str(value or "") if char.isalnum())


def explicit_source_locale(source):
    markers = re.findall(r"(?:^|[_-])(deu|de|eng|en|dut|nld|nl|fr|fra)(?:[_.-]|$)",
                         source.casefold())
    return language(markers[0]) if len(markers) == 1 else ""


def table_records(rows, source, locale="", located=False):
    from itertools import islice
    locale = locale or explicit_source_locale(source.partition("!")[0])
    fields = []
    id_column = None
    rows = iter(rows) if located else enumerate(rows, 1)
    for _, row in islice(rows, 20):
        raw_headers = row
        fields = [header_key(value) for value in row]
        id_column = next((fields.index(key) for key in TABLE_IDS if key in fields), None)
        if id_column is not None:
            break
    if id_column is None:
        raise ValueError("No recognized product ID column")
    for ordinal, row in rows:
        if row is None:
            yield {"source": source, "ordinal": ordinal, "product_id": None,
                   "input_error": "unrecoverable_webshop_tsv_row"}
            continue
        values = {field: str(value).strip() for field, value in zip(fields, row) if value is not None and field}
        raw_id = row[id_column] if id_column < len(row) else None
        if type(raw_id) is float and raw_id.is_integer():
            raw_id = int(raw_id)
        ident = str(raw_id).strip() if raw_id is not None else ""
        if not ident:
            if any(values.values()):
                yield {"source": source, "ordinal": ordinal, "product_id": None}
            continue
        evidence = [value for key, value in values.items() if key in TABLE_TEXT and value]
        for key, name in values.items():
            if key.startswith("header") and key[6:].isdigit() and name and (value := values.get("value" + key[6:])):
                evidence.append(f"{name}: {value} {values.get('unit' + key[6:], '')}".strip())
        supplier = values.get("suppliername") or values.get("suppliergln")
        explicit = {
            code: [{"value": values[key], "source_field": str(raw_headers[fields.index(key)]),
                    "evidence_excerpt": values[key]}]
            for code, key in (("3517", "description"), ("3541", "brand"))
            if values.get(key)
        }
        if "3517" in explicit and locale:
            explicit["3517"][0]["language_code"] = locale
        yield {"product_id": ident, "supplier_id": supplier, "source": source, "ordinal": ordinal,
               "group_id": values.get("articlegroupid") or ident,
               "gtin": values.get("supplierarticlegtin", ""), "manufacturer": supplier or "",
               "gtin_source_field": "SupplierArticleGTIN", "explicit_fields": explicit,
               "evidence": {locale: " | ".join(dict.fromkeys(evidence))[:1800]}, "annotations": []}


WEBSHOP_HEADER = (
    "ArticleGroupID", "SupplierGLN", "SupplierName", "SupplierArticleNumber",
    "SupplierArticleGTIN", "OwnArticleNumber", "Description",
)
MAX_RECORD_CHARS = 4 * 1024 * 1024


def webshop_physical_rows(decoded):
    """Read export rows even when a supplier field begins with a literal quote."""
    header = decoded.readline().rstrip("\r\n").split("\t")
    yield 1, header

    def boundary(line):
        leading = line.split("\t", 7)
        if len(leading) < 7:
            return False
        group, gln = leading[:2]
        return group.isdecimal() and (not gln or gln.isdecimal())

    def parse(lines):
        if lines and all(not line.strip() for line in lines[1:]):
            columns = lines[0].rstrip("\r\n").split("\t")
            if len(columns) == len(header):
                return columns
        try:
            unpacked = list(csv.reader(lines, delimiter="\t", strict=True))
        except csv.Error:
            return None
        if len(unpacked) == 1 and len(unpacked[0]) == len(header):
            return unpacked[0]
        return None

    start = 2
    pending = []
    size = 0
    overflow = False
    for line_number, line in enumerate(decoded, 2):
        if boundary(line):
            if pending or overflow:
                yield start, None if overflow else parse(pending)
            start, pending, size, overflow = line_number, [], 0, False
        elif not pending and not overflow:
            start = line_number
        size += len(line)
        if size > MAX_RECORD_CHARS:
            pending.clear()
            overflow = True
        elif not overflow:
            pending.append(line)
    if pending or overflow:
        yield start, None if overflow else parse(pending)


def delimited_records(stream, source, locale=""):
    sample = stream.peek(8192)[:8192]
    encoding = "utf-16" if sample.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
    if encoding == "utf-8-sig":
        try:
            sample.decode(encoding)
        except UnicodeDecodeError as error:
            if error.reason != "unexpected end of data":
                encoding = "cp1252"
    sample_text = sample.decode(encoding, errors="replace")
    first = sample_text.splitlines()[0] if sample_text else ""
    delimiter = max(("\t", ";", ","), key=first.count)
    if first.count(delimiter) == 0:
        raise ValueError("No recognized delimiter in the table header")
    # TextIOWrapper preserves CSV multiline fields and original row boundaries.
    original_limit = csv.field_size_limit(4 * 1024 * 1024)
    try:
        with TextIOWrapper(stream, encoding=encoding, errors="replace", newline="") as decoded:
            if tuple(first.split("\t")[:len(WEBSHOP_HEADER)]) == WEBSHOP_HEADER:
                yield from table_records(webshop_physical_rows(decoded), source, locale, located=True)
            else:
                yield from table_records(csv.reader(decoded, delimiter=delimiter), source, locale)
    finally:
        csv.field_size_limit(original_limit)


def spreadsheet_records(path):
    from contextlib import closing

    if path.suffix.lower() == ".xlsx":
        import openpyxl
        with closing(openpyxl.load_workbook(path, read_only=True, data_only=True, keep_links=False)) as book:
            for sheet in book:
                locator = f"{path.name}!{sheet.title}"
                rows = ([spreadsheet_value(cell) for cell in row] for row in sheet.iter_rows())
                yield from table_or_error(rows, locator)
    else:
        raise ValueError("Unsupported workbook format")


def spreadsheet_value(cell):
    value = cell.value
    number_format = getattr(cell, "number_format", None) or ""
    if type(value) is int and value >= 0 and re.fullmatch(r"0{2,}", number_format):
        return str(value).zfill(len(number_format))
    return value

def table_or_error(rows, locator):
    try:
        yield from table_records(rows, locator)
    except ValueError as error:
        yield {"source": locator, "ordinal": None, "product_id": None, "input_error": str(error)}


def xml_rows(stream, source, metadata):
    preview = stream.peek(8192).lstrip(b"\xef\xbb\xbf \r\n\t")
    if not re.search(rb"<(?:\w+:)?WebShop(?:XML|\s|>)", preview, re.IGNORECASE):
        raise ValueError("Expected a Webshop or WebShopXML document")
    yield from webshop_rows(stream, source, metadata)


def source_rows(path):
    """Read one supported file, preserving record locators in its original format."""
    suffix = path.suffix.lower()
    if suffix == ".xlsx":
        yield from spreadsheet_records(path)
    elif suffix == ".zip":
        with ZipFile(path) as archive:
            members = list(archive_members(archive))
            if not members:
                raise ValueError("Archive contains no supported supplier exports")
            for member in members:
                with BufferedReader(archive.open(member)) as stream:
                    location = f"{path.name}!{member.filename}"
                    if PurePosixPath(member.filename).suffix.lower() == ".xml":
                        yield from xml_rows(stream, location, {})
                    else:
                        yield from delimited_records(stream, location)
    elif suffix in {".txt", ".tsv", ".csv", ".xml"}:
        with path.open("rb") as stream:
            if suffix == ".xml":
                yield from xml_rows(stream, path.name, {})
            else:
                yield from delimited_records(stream, path.name)
    else:
        raise ValueError(f"Unsupported article input format: {suffix}")
