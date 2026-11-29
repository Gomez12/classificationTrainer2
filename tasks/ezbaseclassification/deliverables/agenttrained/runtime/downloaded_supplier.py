"""Read selected manufacturer export formats into the existing product contract."""

from codecs import getincrementaldecoder
from contextlib import closing, contextmanager
from csv import Error as CsvError, reader
from dataclasses import replace
from itertools import islice
from pathlib import Path
from unicodedata import normalize

from defusedxml.ElementTree import iterparse

from runtime.archives import MAX_FILE, spreadsheet
from runtime.ingest import Product, normalized

from .change_workbook import CHANGE_COLUMNS, model_code_only


LANGUAGE_CODES = {"ger": "de", "deu": "de", "eng": "en", "dut": "nl", "nld": "nl", "fra": "fr", "fre": "fr"}
BMECAT_ROWS = {"ARTICLE", "PRODUCT"}
BMECAT_TRANSACTIONS = {"T_NEW_CATALOG", "T_UPDATE_PRODUCTS", "T_UPDATE_ARTICLES", "T_UPDATE_PRICES"}
XML_LANGUAGE = "{http://www.w3.org/XML/1998/namespace}lang"
ID_HEADERS = ("supplieraid", "supplierpid", "artikelnummer", "artikelnr", "artikelnummerarticleno",
              "bestellnummer", "supplierarticlenumber", "articleid", "productid", "modelidentifier")
TEXT_HEADERS = {
    "descriptionshort": "Name", "descriptionlong": "Description", "kurztext": "Name", "kurztext1": "Name",
    "langtext": "Description", "langtext1": "Description", "artikelbezeichnung": "Name",
    "artikelbezeichnung1": "Name", "articlename": "Name", "articlename1": "Name", "shorttext1": "Name",
    "longtext1": "Description", "produktbezeichnung": "Name", "bezeichnung": "Name", "productnaam": "Name",
    "proname": "Name", "type": "Model",
    "typ": "Model", "marke": "Brand", "herstellermanufacturer": "Brand", "wgrname": "Supplier group",
    "farbe": "Color", "colour": "Color",
}


def language_tag(value):
    value = (value or "").strip().replace("_", "-").lower()
    return LANGUAGE_CODES.get(value, value) or None


def name(element):
    return element.tag.rsplit("}", 1)[-1].upper()


def text(element):
    return " ".join(" ".join(element.itertext()).split())


def metadata_language(path):
    stem = path.stem.lower()
    for marker, language in (("_deu_", "de"), ("_eng_", "en"), ("_dut_", "nl")):
        if marker in stem:
            return language
    return None


def is_bmecat(path):
    with path.open("rb") as stream:
        first = next(iterparse(stream, events=("start",)), None)
        return bool(first and name(first[1]) == "BMECAT")


def bmecat_record(element, path, ordinal, metadata):
    row = {"SupplierId": metadata.get("supplier")}
    descriptions = {"DESCRIPTION_SHORT": {}, "DESCRIPTION_LONG": {}}
    brands = []
    for field in element.iter():
        tag = name(field)
        if tag in {"SUPPLIER_AID", "SUPPLIER_PID"} and "ProductId" not in row:
            row["ProductId"] = text(field)
        elif tag in descriptions:
            locale = language_tag(field.get(XML_LANGUAGE) or field.get("lang") or field.get("language"))
            value = text(field)
            if value:
                descriptions[tag].setdefault(locale, value)
                if locale:
                    metadata.setdefault("localized_evidence", set()).add(locale)
        elif tag == "MANUFACTURER_NAME" and (value := text(field)):
            brands.append(value)
    declared = next(iter(metadata.get("languages", ())), metadata_language(path))
    named = descriptions["DESCRIPTION_SHORT"] or descriptions["DESCRIPTION_LONG"]
    preference = declared if declared in named else None if None in named else next(iter(named), declared)
    row["Language"] = preference or declared
    for field, kind in (("Name", "DESCRIPTION_SHORT"), ("Description", "DESCRIPTION_LONG")):
        if value := descriptions[kind].get(preference) or descriptions[kind].get(None):
            row[field] = value
    if brands:
        row["Brand"] = list(dict.fromkeys(brands))[:4]
    return normalized(row, path.name, f"bmecat:{ordinal}")


def bmecat_records(path, metadata):
    stack = []
    active = False
    ordinal = 0
    with path.open("rb") as stream:
        for event, node in iterparse(stream, events=("start", "end")):
            tag = name(node)
            if event == "start":
                if not stack:
                    if tag != "BMECAT":
                        raise ValueError("The XML root is not a BMEcat catalog")
                    metadata["version"] = node.get("version") or node.get("Version")
                if tag in BMECAT_ROWS and stack and name(stack[-1]) in BMECAT_TRANSACTIONS:
                    active = True
                stack.append(node)
                continue
            stack.pop()
            parent = stack[-1] if stack else None
            parent_name = name(parent) if parent is not None else ""
            if active:
                if tag in BMECAT_ROWS and parent_name in BMECAT_TRANSACTIONS:
                    ordinal += 1
                    yield bmecat_record(node, path, ordinal, metadata)
                    active = False
                else:
                    continue
            elif tag == "SUPPLIER_NAME" and parent_name == "SUPPLIER":
                metadata.setdefault("supplier", text(node))
            elif tag == "LANGUAGE" and parent_name == "CATALOG":
                if value := language_tag(text(node)):
                    values = metadata.setdefault("languages", [])
                    if value not in values:
                        values.append(value)
            node.clear()
            if parent is not None:
                parent.remove(node)


def header_key(value):
    return "".join(char for char in normalize("NFKC", str(value or "")).casefold() if char.isalnum())


def table_records(rows, path, sheet, metadata, *, for_classification=False):
    header = None
    for index, row in enumerate(islice(rows, 15), 1):
        columns = [header_key(value) for value in row]
        found = next((columns.index(alias) for alias in ID_HEADERS if alias in columns), None)
        if found is not None:
            header = found, columns, index
            break
    if header is None:
        metadata.setdefault("sheets_without_article_header", []).append(sheet)
        return
    id_column, columns, start = header
    descriptions = [(column, TEXT_HEADERS[key]) for column, key in enumerate(columns) if key in TEXT_HEADERS]
    if not descriptions:
        metadata.setdefault("sheets_with_identifiers_only", []).append(sheet)
    tag = metadata_language(path)
    change_sheet = for_classification and CHANGE_COLUMNS.issubset(columns)
    for ordinal, cells in enumerate(rows, start + 1):
        if not any(cell not in (None, "") for cell in cells):
            continue
        row = {"ProductId": cells[id_column] if id_column < len(cells) else None, "Language": tag}
        for column, key in descriptions:
            if column < len(cells) and cells[column] not in (None, ""):
                row.setdefault(key, []).append(cells[column])
        product = normalized(row, path.name, f"{sheet}:{ordinal}")
        if change_sheet and model_code_only(row):
            product = replace(product, evidence="")
        yield product


@contextmanager
def csv_rows(path, metadata):
    with path.open("rb") as stream:
        sample = stream.read(65536)
    try:
        getincrementaldecoder("utf-8-sig")().decode(sample, final=False)
        encoding = "utf-8-sig"
    except UnicodeDecodeError:
        encoding = "cp1252"
    fields = sample.splitlines()[0] if sample else b""
    header = {separator: fields.count(separator.encode()) for separator in (";", "\t", ",")}
    delimiter = max(header, key=header.get)
    if not header[delimiter]:
        raise ValueError("No supported separator exists in the CSV header")
    metadata["encoding"] = encoding
    metadata["delimiter"] = delimiter
    try:
        with path.open("r", encoding=encoding, newline="") as stream:
            yield reader(stream, delimiter=delimiter, strict=True)
    except CsvError as error:
        raise ValueError("Malformed supplier CSV record") from error


def csv_records(path, metadata):
    with csv_rows(path, metadata) as rows:
        yield from table_records(rows, path, "csv", metadata)


def xlsx_records(path, metadata):
    if path.stat().st_size > MAX_FILE:
        raise ValueError("The supplier workbook exceeds its permitted size")
    with closing(spreadsheet(path.read_bytes())) as sheets:
        for sheet, rows in sheets:
            yield from table_records(iter(rows), path, sheet, metadata)


def xls_records(path, metadata):
    import xlrd

    if path.stat().st_size > MAX_FILE:
        raise ValueError("The legacy workbook exceeds its permitted size")
    try:
        workbook = xlrd.open_workbook(str(path), on_demand=True)
    except xlrd.XLRDError as error:
        raise ValueError("The legacy workbook could not be decoded") from error
    try:
        for index, sheet_name in enumerate(workbook.sheet_names()):
            sheet = workbook.sheet_by_index(index)
            yield from table_records((sheet.row_values(row) for row in range(sheet.nrows)), path, sheet_name, metadata)
            workbook.unload_sheet(index)
    finally:
        workbook.release_resources()


def datanorm_records(path, metadata):
    metadata["encoding"] = "cp850"
    with path.open("r", encoding="cp850", newline="") as stream:
        if not stream.readline(65536).startswith("V"):
            raise ValueError("No DATANORM catalog preamble was found")
        for ordinal, line in enumerate(stream, 2):
            if not line.startswith("A;"):
                continue
            columns = line.rstrip("\r\n").split(";")
            if len(columns) < 6:
                yield Product(path.name, f"datanorm:{ordinal}", None, None, "", "de", "malformed_record")
                continue
            if columns[1] not in {"N", "A"}:
                metadata["excluded_non_current_rows"] = metadata.get("excluded_non_current_rows", 0) + 1
                continue
            row = {"ProductId": columns[2], "Language": "de", "Name": columns[4], "Description": columns[5]}
            yield normalized(row, path.name, f"datanorm:{ordinal}")


def records_for(path: Path, metadata, *, suffix=None):
    suffix = path.suffix.lower() if suffix is None else suffix
    adapters = {".xml": ("BMEcat XML", bmecat_records), ".csv": ("Supplier CSV", csv_records),
                ".xlsx": ("Excel workbook", xlsx_records), ".xls": ("Legacy Excel workbook", xls_records),
                ".001": ("DATANORM", datanorm_records)}
    if suffix not in adapters:
        raise ValueError(f"No article reader is registered for {suffix}")
    format_name, adapter = adapters[suffix]
    metadata["format"] = format_name
    yield from adapter(path, metadata)
