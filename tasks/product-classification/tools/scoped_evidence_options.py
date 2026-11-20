"""Keep article-specific evidence distinct from supplier group descriptions in the model prompt."""

import json

from product_names import DESCRIPTION_FIELDS, TITLE_FIELDS


GROUP_FIELDS = {"kind", "category", "categorie", "catégorie", "collection", "collectie", "kategorie"}
BRAND_FIELDS = {"brand", "merk", "marque", "marke"}
NOTE = (
    " The product object groups the same input evidence by its source fields. Look for variant-specific evidence in "
    "the article description and structured properties. Product names and specifications can describe "
    "a group of related articles. Check that a group statement applies to the variant before using it. "
    "A compatible item, component in a kit, illustration or example of use does not establish what is "
    "being sold. Keep explicit evidence that the delivered item or a decisive variant is unresolved."
)


def structure(evidence):
    output = {}
    for part in evidence.split(" | "):
        field, separator, value = part.partition(": ")
        if not separator:
            output.setdefault("unstructured", []).append(part)
            continue
        label = field.casefold()
        if label in DESCRIPTION_FIELDS:
            group = "article_description"
        elif label in TITLE_FIELDS:
            group = "product_name"
        elif label.startswith("specification") or label.startswith("specificatie"):
            group = "technical_specification"
        elif label in GROUP_FIELDS | BRAND_FIELDS:
            group = "supplier_context"
        else:
            group = "properties"
        output.setdefault(group, {}).setdefault(field, []).append(value)
    priority = ("article_description", "product_name", "properties", "technical_specification",
                "unstructured", "supplier_context")
    return {group: output[group] for group in priority if group in output}


class ScopedEvidenceOptions:
    def __init__(self, model):
        self.model = model

    def choose(self, conversation, count):
        data = json.loads(conversation[-1]["content"])
        if len(data["options"]) != count or not isinstance(data["product"], str):
            raise ValueError("Expected the original article evidence and shortlist")
        data["product"] = structure(data["product"])
        rendered = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
        rendered = rendered.replace("<", "\\u003c").replace(">", "\\u003e")
        instructions = {**conversation[0], "content": conversation[0]["content"].rstrip() + NOTE}
        return self.model.choose([instructions, *conversation[1:-1], {**conversation[-1], "content": rendered}], count)
