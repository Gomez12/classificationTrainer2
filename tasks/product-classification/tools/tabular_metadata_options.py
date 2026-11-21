"""Remove explicitly commercial fields from the tabular semantic request."""

import json
import re

from tabular_article_focus import is_tabular_article


COMMERCIAL_FIELDS = {
    "land van herkomst", "country of origin", "ursprungsland", "pays d'origine",
    "minimale besteleenheid", "minimum order quantity", "minimale bestelhoeveelheid",
    "minimum order", "minimale afname", "mindestbestellmenge", "quantité minimale de commande",
    "netto gewicht(he)", "hoogte (he)", "breedte (he)", "lengte (he)",
}
PRODUCT_PREFIX = re.compile(r'\A\s*\{\s*"product"\s*:\s*')
DECODER = json.JSONDecoder()


def omit_commercial_fields(evidence):
    parts = evidence.split(" | ")
    retained = []
    removed = []
    for part in parts:
        key, separator, _ = part.partition(": ")
        if separator and key.strip().casefold() in COMMERCIAL_FIELDS:
            removed.append(key.strip().casefold())
        else:
            retained.append(part)
    return " | ".join(retained), removed


def applies_to(product):
    return is_tabular_article(product) and bool(omit_commercial_fields(product.evidence)[1])


def replace_original_product(message, original, revised):
    prefix = PRODUCT_PREFIX.match(message)
    if not prefix:
        raise ValueError("Expected the original product field at the start of the model prompt")
    start = prefix.end()
    observed, end = DECODER.raw_decode(message, start)
    if observed != original:
        raise ValueError("The parsed product field does not match its serialized value")
    encoded = json.dumps(revised, ensure_ascii=False).replace("<", "\\u003c").replace(">", "\\u003e")
    return message[:start] + encoded + message[end:]


class TabularMetadataOptions:
    def __init__(self, model):
        self.model = model
        self.applicable = False
        self.last = None

    def prepare(self, product):
        self.applicable = applies_to(product)
        self.last = None

    def choose(self, conversation, count):
        self.last = None
        if not self.applicable:
            return self.model.choose(conversation, count)
        message = conversation[-1]
        payload = json.loads(message["content"])
        if not isinstance(payload.get("product"), str) or len(payload.get("options", ())) != count:
            raise ValueError("Commercial field removal requires the original article and choices")
        content, removed = omit_commercial_fields(payload["product"])
        if not removed:
            return self.model.choose(conversation, count)
        encoded = replace_original_product(message["content"], payload["product"], content)
        focused = [*conversation[:-1], {**message, "content": encoded}]
        self.last = {
            "reference_tokens": self.model.encode(conversation)["input_ids"].shape[-1],
            "focused_tokens": self.model.encode(focused)["input_ids"].shape[-1],
            "removed_fields": removed,
        }
        return self.model.choose(focused, count)
