"""Read supplier export articles for the experimental dirty-input comparison."""

from dataclasses import dataclass
from html import unescape
from pathlib import Path
import re

from defusedxml.ElementTree import iterparse

from runtime.archives import MAX_FILE, spreadsheet
from runtime.ingest import Product, normalized


@dataclass(frozen=True)
class ArticleRecord:
    group: str
    product: Product


def local_name(element):
    return element.tag.rsplit("}", 1)[-1]


def text(value):
    if value is None:
        return ""
    return " ".join(re.sub(r"<[^>]{1,300}>", " ", unescape(str(value)[:4000])).split())


def children(element):
    return {local_name(child): child for child in element}


def evidence(fields, label, value):
    label, value = text(label), text(value)
    normalized_label = label.casefold()
    if (label and value and not value.startswith(("https://", "http://"))
            and not any(part in normalized_label for part in ("classific", "etim", "commodity", "price", "prijs"))):
        fields.setdefault(label, value)


def xml_records(path, observe):
    """Emit article variants from WebshopXML while retaining only the current article."""
    with path.open("rb") as stream:
        stack = []
        article_depth = None
        group_number = article_number = 0
        language = None
        group_id = None
        group_fields = {}
        header_names = {}
        supplier = None
        for event, element in iterparse(stream, events=("start", "end"), forbid_dtd=True):
            tag = local_name(element)
            if event == "start":
                stack.append((tag, element))
                depth = len(stack)
                if depth > 96:
                    raise ValueError("XML nesting exceeds the supported depth")
                if depth == 1:
                    if tag != "Webshop":
                        raise ValueError("Expected an EZ-base Webshop XML export")
                    language = element.get("language")
                if depth == 3 and tag == "ArticleGroup" and stack[1][0] == "ArticleGroups":
                    group_number += 1
                    group_id = element.get("id") or f"group:{group_number}"
                    group_fields, header_names, supplier = {}, {}, None
                if (group_id is not None and tag == "Article" and stack[-2][0] == "Articles"
                        and article_depth is None):
                    article_depth = depth
                continue

            depth = len(stack)
            if article_depth is not None and depth > article_depth:
                stack.pop()
                continue
            if article_depth == depth:
                values = children(element)
                article_number += 1
                row = {
                    "ProductId": text(getattr(values.get("ArticleNumber"), "text", None)) or element.get("id"),
                    "SupplierId": supplier,
                    "Language": language,
                }
                evidence(row, "Description", getattr(values.get("Description"), "text", None))
                row.update(group_fields)
                properties = values.get("SupplierProperties")
                if properties is not None:
                    for item in properties:
                        label = header_names.get(item.get("header"))
                        value = children(item).get("Value")
                        if label and value is not None:
                            evidence(row, label, " ".join(filter(None, [text(value.text), text(item.get("unit"))])))
                yield ArticleRecord(group_id, normalized(row, path.name, f"article:{article_number}"))
                article_depth = None
                if article_number % 500 == 0:
                    observe(stream.tell())
            elif group_id is not None:
                parent = stack[-2][0] if depth > 1 else None
                if depth == 4:
                    if tag in {"Name", "Brand", "Kind"}:
                        evidence(group_fields, tag, element.text)
                    elif tag == "Supplier":
                        supplier = element.get("id") or element.get("gln")
                elif depth == 6 and tag == "Header" and parent == "Specification":
                    evidence(group_fields, f"Specification {len(group_fields)}", element.text)
                elif tag == "SupplierHeader" and parent == "SupplierHeaders":
                    if element.get("id") and element.get("name"):
                        header_names[element.get("id")] = element.get("name")
                if depth == 3 and tag == "ArticleGroup":
                    group_id = None
            stack.pop()
            if stack:
                stack[-1][1].remove(element)
            element.clear()
        observe(stream.tell())


def xlsx_records(path, observe):
    with path.open("rb") as stream:
        raw = stream.read(MAX_FILE + 1)
    if len(raw) > MAX_FILE:
        raise ValueError("Workbook exceeds the supported size limit")
    for sheet, rows in spreadsheet(raw):
        data = iter(rows)
        headers = next(data, ())
        if "SupplierArticleNumber" not in headers and "ArticleID" not in headers:
            raise ValueError("Expected an EZ-base article workbook header")
        for index, cells in enumerate(data, 2):
            if not any(value not in (None, "") for value in cells):
                continue
            values = dict(zip(headers, cells))
            row = {
                "ProductId": values.get("SupplierArticleNumber") or values.get("ArticleID") or values.get("OwnArticleNumber"),
                "SupplierId": values.get("SupplierGLN"),
            }
            for field in ("Description", "ArticleName", "Kind", "Type", "Brand", "SpecificationHeader", "SpecificationFooter"):
                evidence(row, field, values.get(field))
            for number in range(1, len(headers) + 1):
                header, value = values.get(f"Header{number}"), values.get(f"Value{number}")
                if not header or value is None:
                    continue
                evidence(row, header, " ".join(filter(None, [text(value), text(values.get(f"Unit{number}"))])))
            group = text(values.get("ArticleGroupID")) or f"{sheet}:{index}"
            yield ArticleRecord(group, normalized(row, path.name, f"{sheet}:{index}"))
    observe(len(raw))


def records(path: Path, observe):
    if path.suffix.lower() == ".xml":
        yield from xml_records(path, observe)
    elif path.suffix.lower() == ".xlsx":
        yield from xlsx_records(path, observe)
    else:
        raise ValueError(f"Unsupported trial input type: {path.suffix}")
