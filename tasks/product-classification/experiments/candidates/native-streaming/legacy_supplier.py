"""Stream article variants from legacy WebShopXML supplier exports."""

from defusedxml.ElementTree import iterparse

from .ingest import normalized
from .supplier_adapters import ArticleRecord, children, evidence, local_name, text
from .supplier_archive import archive_language


MAX_LEGACY_XML_BYTES = 1024 ** 3


def is_legacy_webshop(path):
    with path.open("rb") as stream:
        _, root = next(iterparse(stream, events=("start",), forbid_dtd=True))
        return local_name(root) == "WebShopXML"


def variants(detail):
    if detail is not None:
        for subspec in detail:
            if local_name(subspec) == "SubSpec":
                yield from (item for item in subspec if local_name(item) == "ProductDetail")


def legacy_records(path):
    if path.stat().st_size > MAX_LEGACY_XML_BYTES:
        raise ValueError("Legacy WebShopXML exceeds the supported file size")
    group_number = article_number = 0
    with path.open("rb") as stream:
        stack = []
        language = None
        for event, node in iterparse(stream, events=("start", "end"), forbid_dtd=True):
            if event == "start":
                stack.append(node)
                if len(stack) > 96:
                    raise ValueError("Legacy WebShopXML nesting exceeds the supported depth")
                if len(stack) == 1:
                    if local_name(node) != "WebShopXML":
                        raise ValueError("Unexpected legacy WebShopXML root")
                    declared = node.get("language")
                    language = archive_language(declared) or declared
                continue
            depth = len(stack)
            if depth == 2 and local_name(node) == "ProductGroup":
                group_number += 1
                group_id = node.get("ID") or f"group:{group_number}"
                fields = children(node)
                headers = fields.get("ProductGroupHeaders")
                labels = {header.get("ID"): header.get("Description") for header in headers
                          if local_name(header) == "Header"} if headers is not None else {}
                group_values = {"Language": language}
                supplier = fields.get("Supplier")
                if supplier is not None:
                    group_values["SupplierId"] = supplier.get("GLN") or supplier.get("ID")
                for label, tag in (("Name", "ProductName"), ("Brand", "Brand"), ("Specification", "Spec")):
                    evidence(group_values, label, getattr(fields.get(tag), "text", None))
                for item in variants(fields.get("ProductGroupDetails")):
                    article_number += 1
                    detail = children(item)
                    row = {**group_values, "ProductId": next((
                        value for tag in ("ProductNumber", "OwnProductNumber", "ManufacturerProductNumber", "ProductGTIN")
                        if (value := text(getattr(detail.get(tag), "text", None)))
                    ), None)}
                    evidence(row, "Description", getattr(detail.get("ProductDescription"), "text", None))
                    evidence(row, "Type", getattr(detail.get("Type"), "text", None))
                    properties = detail.get("ProductDetailValues")
                    if properties is not None:
                        for cell in properties:
                            label = labels.get(cell.get("ID"))
                            if label:
                                evidence(row, label, " ".join(filter(None, (cell.text, cell.get("Unit")))))
                    yield ArticleRecord(group_id, normalized(row, path.name, f"product:{article_number}"))
            if depth == 2 or (depth > 2 and local_name(stack[1]) != "ProductGroup"):
                stack[-2].remove(node)
                node.clear()
            stack.pop()
