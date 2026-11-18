"""Choose the appropriate supplier reader when opening an input file."""

from contextlib import closing
from xml.etree.ElementTree import ParseError
from zipfile import BadZipFile

from defusedxml.common import DefusedXmlException
from defusedxml.ElementTree import iterparse
from openpyxl.utils.exceptions import InvalidFileException

from .archives import MAX_FILE, spreadsheet
from .ingest import Product, safe_parse
from .supplier_adapters import local_name, xml_records, xlsx_records


def is_supplier_xml(path):
    with path.open("rb") as stream:
        _, root = next(iterparse(stream, events=("start",), forbid_dtd=True))
        return local_name(root) == "Webshop"


def is_supplier_workbook(raw):
    recognized = False
    with closing(spreadsheet(raw)) as sheets:
        for _, rows in sheets:
            headers = next(rows, ())
            if not ({"SupplierArticleNumber", "ArticleID"} & set(headers)):
                return False
            recognized = True
    return recognized


def iter_file_products(path, suffix):
    """Yield each article or a structured failure from the selected file parser."""
    try:
        if suffix == ".xml" and is_supplier_xml(path):
            emitted = False
            for record in xml_records(path, lambda _: None):
                emitted = True
                yield record.product
            if not emitted:
                yield Product(path.name, "$", None, None, "", "und", "no_product_records")
            return
        with path.open("rb") as stream:
            raw = stream.read(MAX_FILE + 1)
        if suffix == ".xlsx" and len(raw) <= MAX_FILE and is_supplier_workbook(raw):
            emitted = False
            for record in xlsx_records(path, lambda _: None):
                emitted = True
                yield record.product
            if not emitted:
                yield Product(path.name, "$", None, None, "", "und", "no_product_records")
            return
        yield from safe_parse(raw, path.name, suffix)
    except OSError:
        yield Product(path.name, "$", None, None, "", "und", "input_unreadable")
    except (BadZipFile, DefusedXmlException, InvalidFileException, ParseError, StopIteration, ValueError):
        yield Product(path.name, "$", None, None, "", "und", "malformed_or_unsafe_input")
