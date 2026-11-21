"""Present verified article fields to the existing semantic choice prompt."""

from functools import lru_cache
import json

from legacy_article_search import confirmed_article_alias, confirmed_sentences, exact_alias, normalized_legacy_fields


@lru_cache(maxsize=512)
def focused_article_evidence(evidence, condition="all"):
    fields = normalized_legacy_fields(evidence)
    if not fields:
        return None
    title = fields["title"][:160]
    details = confirmed_sentences(title, fields["specification"])
    if condition == "confirmed_alias" and not exact_alias(title, details):
        return None
    if condition == "confirmed_article" and not confirmed_article_alias(title, fields["specification"], details):
        return None
    return " | ".join([f"Name: {title}", *(f"Specification: {text}" for text in details)])


class LegacyArticleOptions:
    def __init__(self, model, condition="all"):
        self.model = model
        self.condition = condition
        self.article = None

    def prepare(self, product):
        self.article = focused_article_evidence(product.evidence, self.condition)

    def choose(self, conversation, count):
        if self.article is None:
            return self.model.choose(conversation, count)
        payload = json.loads(conversation[-1]["content"])
        if not isinstance(payload["product"], str) or len(payload["options"]) != count:
            raise ValueError("Expected the ordinary article evidence and unchanged options")
        payload["product"] = self.article
        content = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        content = content.replace("<", "\\u003c").replace(">", "\\u003e")
        return self.model.choose([*conversation[:-1], {**conversation[-1], "content": content}], count)
