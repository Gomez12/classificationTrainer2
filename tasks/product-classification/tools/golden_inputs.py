"""Replay synthetic evaluation cases through the supplier and generic readers."""

from collections import defaultdict
import json
from xml.etree import ElementTree as ET
from zipfile import ZIP_DEFLATED, ZipFile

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
        specifications = tuple(fields.get("group_specifications", ()))
        key = row["group"], fields["name"], tuple(fields["attributes"]), specifications
        if key not in nodes:
            group = ET.SubElement(groups, "ArticleGroup", {"id": f"fixture-{len(nodes) + 1}"})
            ET.SubElement(group, "Name").text = fields["name"]
            ET.SubElement(group, "Supplier", {"id": "SYNTHETIC-XML"})
            headers = ET.SubElement(group, "SupplierHeaders")
            for column, label in enumerate(fields["attributes"]):
                ET.SubElement(headers, "SupplierHeader", {"id": str(column), "name": label})
            if specifications:
                specifications_node = ET.SubElement(group, "Specifications")
                for specification in specifications:
                    item = ET.SubElement(specifications_node, "Specification")
                    ET.SubElement(item, "Header").text = specification
            nodes[key] = ET.SubElement(group, "Articles")
        article = ET.SubElement(nodes[key], "Article", {"id": f"internal-{identity}"})
        ET.SubElement(article, "ArticleNumber").text = identity
        ET.SubElement(article, "Description").text = fields["description"]
        attrs = ET.SubElement(article, "SupplierProperties")
        for column, value in enumerate(fields["attributes"].values()):
            ET.SubElement(ET.SubElement(attrs, "Property", {"header": str(column)}), "Value").text = value
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def legacy_xml_export(path, rows, language):
    root = ET.Element("WebShopXML", {"language": language})
    reserved = {"Brand", "Specification", "Type"}
    for number, row in enumerate(rows, 1):
        fields = row["input"]
        attributes = fields["attributes"]
        group = ET.SubElement(root, "ProductGroup", {"ID": f"fixture-{number}"})
        ET.SubElement(group, "ProductName").text = fields["name"]
        ET.SubElement(group, "Supplier", {"ID": "SYNTHETIC-LEGACY-XML"})
        for key, tag in (("Brand", "Brand"), ("Specification", "Spec")):
            if value := attributes.get(key):
                ET.SubElement(group, tag).text = value
        headers = ET.SubElement(group, "ProductGroupHeaders")
        detail = ET.SubElement(ET.SubElement(ET.SubElement(group, "ProductGroupDetails"), "SubSpec"), "ProductDetail")
        ET.SubElement(detail, "ProductNumber").text = row["id"]
        ET.SubElement(detail, "ProductDescription").text = fields["description"]
        if value := attributes.get("Type"):
            ET.SubElement(detail, "Type").text = value
        properties = ET.SubElement(detail, "ProductDetailValues")
        for index, (key, value) in enumerate(attributes.items(), 1):
            if key not in reserved:
                ET.SubElement(headers, "Header", {"ID": str(index), "Description": key})
                ET.SubElement(properties, "Value", {"ID": str(index)}).text = value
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


def table_archive(path, rows):
    context_fields = {"SpecificationHeader", "SpecificationFooter", "Kind", "Type"}
    columns = ["ArticleGroupID", "SupplierArticleNumber", "ArticleID", "SupplierGLN",
               "ArticleName", "Description", "Kind", "Type", "SpecificationHeader", "SpecificationFooter"]
    entries = []
    largest = 0
    for row in rows:
        fields = row["input"]
        attributes = fields["attributes"]
        fixed = [row["group"], row["id"], f"internal-{row['id']}", "SYNTHETIC-ZIP-TSV",
                 fields["name"], fields["description"], *(attributes.get(key, "") for key in columns[6:])]
        dynamic = [value for name, item in attributes.items() if name not in context_fields for value in (name, item)]
        entries.append(fixed + dynamic)
        largest = max(largest, len(dynamic) // 2)
    columns += [column for number in range(1, largest + 1) for column in (f"Header{number}", f"Value{number}")]
    lines = ["\t".join(columns)]
    for entry in entries:
        safe = [str(value).replace("\t", " ").replace("\r", " ").replace("\n", " ").strip() for value in entry]
        lines.append("\t".join(safe + [""] * (len(columns) - len(safe))))
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("articles.txt", "\n".join(lines) + "\n")


def supplier_products(rows, folder, file_reader=None):
    by_format = defaultdict(list)
    for row in rows:
        by_format[row["format"], row["language"] if row["format"] in {"xml", "legacy-xml"} else None].append(row)
    products = {}
    for number, ((file_format, language), synthetic) in enumerate(by_format.items()):
        extension = "xml" if file_format == "legacy-xml" else file_format
        path = folder / f"synthetic-export-{number}.{extension}"
        if file_format == "json":
            payload = [{"sku": row["id"], "Name": row["input"]["name"], "Description": row["input"]["description"],
                        "Language": row["language"], **row["input"]["attributes"]} for row in synthetic]
            path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        else:
            if file_format == "xml":
                xml_export(path, synthetic, language)
            elif file_format == "legacy-xml" and file_reader:
                legacy_xml_export(path, synthetic, language)
            elif file_format == "xlsx":
                workbook_export(path, synthetic)
            elif file_format == "zip" and file_reader:
                table_archive(path, synthetic)
            else:
                raise ValueError(f"Unsupported synthetic input format: {file_format}")
        if file_reader:
            parsed = file_reader(path, "." + extension)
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
