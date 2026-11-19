"""Stream supplier tabular exports whose quote characters are literal."""

import re

from .ingest import Product, normalized
from .supplier_adapters import ArticleRecord, evidence


MAX_SUPPLIER_TABULAR_BYTES = 512 * 1024 ** 2
MAX_ROW_CHARS = 2 * 1024 ** 2
FIELDS = ("ArticleName", "Description", "Kind", "Type", "Brand", "SpecificationHeader", "SpecificationFooter")


def split_row(line):
    if len(line) > MAX_ROW_CHARS:
        raise ValueError("Supplier row exceeds the supported length")
    return line.rstrip("\r\n").split("\t")


def supplier_columns(path):
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        header = split_row(stream.readline(MAX_ROW_CHARS + 1))
    names = set(header)
    if ("ArticleGroupID" in names and names & {"SupplierArticleNumber", "ArticleID"}
            and names & {"ArticleName", "Description"}):
        if len(names) != len(header):
            raise ValueError("Duplicate supplier table headers")
        return header
    return None


def tabular_records(path, headers):
    if path.stat().st_size > MAX_SUPPLIER_TABULAR_BYTES:
        raise ValueError("Supplier table exceeds the supported file size")
    attributes = [field[6:] for field in headers if re.fullmatch(r"Header[0-9]+", field)]
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        if split_row(stream.readline(MAX_ROW_CHARS + 1)) != headers:
            raise ValueError("Supplier table headers changed")
        row_number = 1
        while line := stream.readline(MAX_ROW_CHARS + 1):
            row_number += 1
            cells = split_row(line)
            if not any(cells):
                continue
            locator = f"row:{row_number}"
            if len(cells) != len(headers):
                yield ArticleRecord(locator, Product(path.name, locator, None, None, "", "und", "malformed_record"))
                continue
            values = dict(zip(headers, cells))
            row = {
                "ProductId": values.get("SupplierArticleNumber") or values.get("ArticleID") or values.get("OwnArticleNumber"),
                "SupplierId": values.get("SupplierGLN"),
            }
            for field in FIELDS:
                evidence(row, field, values.get(field))
            for suffix in attributes:
                label, value = values[f"Header{suffix}"], values.get(f"Value{suffix}")
                if label and value:
                    evidence(row, label, " ".join(filter(None, (value, values.get(f"Unit{suffix}")))))
            group = values["ArticleGroupID"] or locator
            yield ArticleRecord(group, normalized(row, path.name, locator))
