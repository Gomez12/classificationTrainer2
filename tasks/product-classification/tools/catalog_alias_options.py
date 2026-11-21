"""Provide a versioned normalized role hint without changing candidate paths."""

import json

from catalog_alias_search import CatalogAliasSearch


class CatalogAliasOptions:
    def __init__(self, model, enabled):
        self.model = model
        self.enabled = enabled
        self.hint = None

    def prepare(self, engine, product):
        if not isinstance(engine.search, CatalogAliasSearch):
            raise ValueError("Catalog alias evidence requires the same alias retrieval scope")
        proposal = engine.search.substitute(product.evidence, product.language.split("-", 1)[0])
        self.hint = None if proposal is None or not self.enabled else " ".join(proposal[1])

    def choose(self, conversation, count):
        if self.hint is None:
            return self.model.choose(conversation, count)
        message = conversation[-1]
        payload = json.loads(message["content"])
        if not isinstance(payload.get("product"), str) or len(payload["options"]) != count:
            raise ValueError("Catalog alias evidence requires the original model request")
        payload["normalized_product_term"] = self.hint
        serialized = json.dumps(payload, ensure_ascii=False).replace("<", "\\u003c").replace(">", "\\u003e")
        return self.model.choose([*conversation[:-1], {**message, "content": serialized}], count)
