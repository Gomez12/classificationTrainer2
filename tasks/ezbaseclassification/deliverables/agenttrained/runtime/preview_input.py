"""Route supplier export files through the readers for their observed layout."""

from contextlib import closing
from itertools import chain, islice
from xml.etree.ElementTree import ParseError
from zipfile import BadZipFile
from zlib import error as DeflateError

from defusedxml.common import DefusedXmlException
from openpyxl.utils.exceptions import InvalidFileException

from runtime.archives import MAX_FILE, spreadsheet
from runtime.ingest import PRODUCT_KEYS, Product, tabular
from runtime.supplier_input import iter_file_products as existing_reader

from .downloaded_supplier import ID_HEADERS, TEXT_HEADERS, csv_rows, header_key, is_bmecat, records_for, table_records


VENDOR_IDENTIFIERS = set(ID_HEADERS) - {"supplierarticlenumber", "articleid", "productid"}
VENDOR_DESCRIPTIONS = {key for key, value in TEXT_HEADERS.items() if value in {"Name", "Description"}}
ORIGINAL_WORKBOOK_IDENTIFIERS = {"SupplierArticleNumber", "ArticleID"}
MALFORMED_INPUT = (EOFError, DeflateError, NotImplementedError, BadZipFile, DefusedXmlException,
                   InvalidFileException, ParseError, StopIteration, ValueError)


def vendor_table(rows):
    for row in islice(rows, 15):
        columns = {header_key(value) for value in row}
        if columns.intersection(ID_HEADERS):
            return bool(columns.intersection(VENDOR_IDENTIFIERS) or columns.intersection(VENDOR_DESCRIPTIONS))
    return False


def vendor_sheet(prefix):
    return bool(prefix) and ORIGINAL_WORKBOOK_IDENTIFIERS.isdisjoint(prefix[0]) and vendor_table(iter(prefix))


def vendor_workbook(raw):
    with closing(spreadsheet(raw)) as sheets:
        return any(vendor_sheet(tuple(islice(rows, 15))) for _, rows in sheets)


def workbook_records(path, raw):
    metadata = {}
    with closing(spreadsheet(raw)) as sheets:
        for sheet, rows in sheets:
            prefix = tuple(islice(rows, 15))
            records = chain(prefix, rows)
            if vendor_sheet(prefix):
                yield from table_records(records, path, sheet, metadata, for_classification=True)
            elif prefix and (PRODUCT_KEYS.intersection(header_key(value) for value in prefix[0])
                             or ORIGINAL_WORKBOOK_IDENTIFIERS.intersection(prefix[0])):
                yield from tabular(records, path.name, f"{sheet}:")


def vendor_layout(path, suffix):
    if suffix == ".xml":
        return is_bmecat(path)
    if suffix == ".csv":
        try:
            with csv_rows(path, {}) as rows:
                return vendor_table(rows)
        except ValueError:
            return False
    return suffix in {".xls", ".001"}


def read_products(path, suffix):
    if suffix == ".xlsx":
        with path.open("rb") as stream:
            raw = stream.read(MAX_FILE + 1)
        if len(raw) <= MAX_FILE and vendor_workbook(raw):
            return workbook_records(path, raw)
    elif vendor_layout(path, suffix):
        return records_for(path, {}, suffix=suffix)
    return existing_reader(path, suffix)


def failure(path, reason):
    return Product(path.name, "$", None, None, "", "und", reason)


def iter_file_products(path, suffix):
    """Preserve normal preview records and use a dedicated reader for recognized exports."""
    try:
        with closing(read_products(path, suffix)) as articles:
            first = next(articles, None)
            if first is None:
                yield failure(path, "no_product_records")
            else:
                yield first
                yield from articles
    except OSError:
        yield failure(path, "input_unreadable")
    except MALFORMED_INPUT:
        yield failure(path, "malformed_or_unsafe_input")
    except ModuleNotFoundError as error:
        if suffix != ".xls" or error.name != "xlrd":
            raise
        yield failure(path, "unsupported_format")
