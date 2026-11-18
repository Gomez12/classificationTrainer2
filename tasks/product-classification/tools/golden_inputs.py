"""Replay synthetic evaluation cases through the supplier and generic readers."""

from collections import defaultdict
import json
from xml.etree import ElementTree as ET

from openpyxl import Workbook

from dirty_adapters import records
from runtime.ingest import safe_parse


def xml_export(path, rows, language):
    root = ET.Element("Webshop", {"language": language})
    groups = ET.SubElement(root, "ArticleGroups")
    nodes = {}
    for row in rows:
        fields = row["input"]
        identity = row["id"]
        key = row["group"], fields["name"], tuple(fields["attributes"])
        if key not in nodes:
            group = ET.SubElement(groups, "ArticleGroup", {"id": f"fixture-{len(nodes) + 1}"})
            ET.SubElement(group, "Name").text = fields["name"]
            ET.SubElement(group, "Supplier", {"id": "SYNTHETIC-XML"})
            headers = ET.SubElement(group, "SupplierHeaders")
            for column, label in enumerate(fields["attributes"]):
                ET.SubElement(headers, "SupplierHeader", {"id": str(column), "name": label})
            nodes[key] = ET.SubElement(group, "Articles")
        article = ET.SubElement(nodes[key], "Article", {"id": f"internal-{identity}"})
        ET.SubElement(article, "ArticleNumber").text = identity
        ET.SubElement(article, "Description").text = fields["description"]
        attrs = ET.SubElement(article, "SupplierProperties")
        for column, value in enumerate(fields["attributes"].values()):
            ET.SubElement(ET.SubElement(attrs, "Property", {"header": str(column)}), "Value").text = value
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def workbook_export(path, rows):
    workbook = Workbook()
    sheet = workbook.active
    count = max(len(row["input"]["attributes"]) for row in rows)
    headers = [name for index in range(1, count + 1) for name in (f"Header{index}", f"Value{index}")]
    sheet.append(["ArticleGroupID", "SupplierArticleNumber", "SupplierGLN", "ArticleName", "Description", *headers])
    for row in rows:
        fields = row["input"]
        attributes = [value for item in fields["attributes"].items() for value in item]
        sheet.append([row["group"], row["id"], "SYNTHETIC-XLSX", fields["name"], fields["description"], *attributes])
    workbook.save(path)


def supplier_products(rows, folder, file_reader=None):
    by_format = defaultdict(list)
    for row in rows:
        by_format[row["format"], row["language"] if row["format"] == "xml" else None].append(row)
    products = {}
    for number, ((file_format, language), synthetic) in enumerate(by_format.items()):
        path = folder / f"synthetic-export-{number}.{file_format}"
        if file_format == "json":
            payload = [{"sku": row["id"], "Name": row["input"]["name"], "Description": row["input"]["description"],
                        "Language": row["language"], **row["input"]["attributes"]} for row in synthetic]
            path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        else:
            if file_format == "xml":
                xml_export(path, synthetic, language)
            elif file_format == "xlsx":
                workbook_export(path, synthetic)
            else:
                raise ValueError(f"Unsupported synthetic input format: {file_format}")
        if file_reader:
            parsed = file_reader(path, "." + file_format)
        elif file_format == "json":
            parsed = safe_parse(path.read_bytes(), path.name, ".json")
        else:
            parsed = (record.product for record in records(path, lambda _: None))
        for product in parsed:
            if product.reason or product.product_id in products:
                raise ValueError(f"Synthetic export lost its record identity at {product.location}")
            products[product.product_id] = product
    if set(products) != {row["id"] for row in rows}:
        raise ValueError("Synthetic exports did not preserve all product identifiers")
    return products
