"""Distinguish article fields from supplier and compatibility context."""

import json

from article_context_options import ILLUSTRATED_REFERENCE_FIELDS
from article_field_retrieval import SERIES_FIELDS
from catalog_retrieval import REFERENCE_FIELDS
from product_names import DESCRIPTION_FIELDS, TITLE_FIELDS
from xml_context_evidence import NUMBERED_SPECIFICATION, has_distinct_xml_article


SUPPLIER_FIELDS = SERIES_FIELDS | {"brand", "merk", "kind", "type", "specificationheader", "specificationfooter"}
COMPATIBILITY_FIELDS = REFERENCE_FIELDS | ILLUSTRATED_REFERENCE_FIELDS


def evidence_sections(evidence, group_title):
    sections = {"article": [], "properties": [], "supplier_context": [], "compatibility": []}
    for item in evidence.split(" | "):
        field, _, _ = item.partition(": ")
        key = field.strip().casefold()
        if key in COMPATIBILITY_FIELDS:
            section = "compatibility"
        elif key in SUPPLIER_FIELDS or NUMBERED_SPECIFICATION.fullmatch(key) or (group_title and key in TITLE_FIELDS):
            section = "supplier_context"
        elif key in TITLE_FIELDS | DESCRIPTION_FIELDS:
            section = "article"
        else:
            section = "properties"
        sections[section].append(item)
    if not sections["article"]:
        return None
    return {name: items for name, items in sections.items() if items}


class StructuredEvidenceOptions:
    def __init__(self, model):
        self.model = model
        self.applied = False

    def prepare(self, product):
        self.group_title = has_distinct_xml_article(product)
        self.applied = False

    def choose(self, conversation, count):
        message = conversation[-1]
        payload = json.loads(message["content"])
        if len(payload["options"]) != count or not isinstance(payload["product"], str):
            raise ValueError("The structured view requires the original evidence and candidates")
        sections = evidence_sections(payload["product"], self.group_title)
        if sections is None:
            return self.model.choose(conversation, count)
        payload["product"] = sections
        self.applied = True
        content = json.dumps(payload, ensure_ascii=False).replace("<", "\\u003c").replace(">", "\\u003e")
        return self.model.choose([*conversation[:-1], {**message, "content": content}], count)
