"""Present verified article fields to the existing semantic choice prompt."""

from functools import lru_cache
import json

from legacy_article_search import confirmed_sentences, normalized_legacy_fields


@lru_cache(maxsize=512)
def focused_article_evidence(evidence):
    fields = normalized_legacy_fields(evidence)
    if not fields:
        return None
    title = fields["title"][:160]
    details = confirmed_sentences(title, fields["specification"])
    return " | ".join([f"Name: {title}", *(f"Specification: {text}" for text in details)])


class LegacyArticleOptions:
    def __init__(self, model):
        self.model = model
        self.article = None

    def prepare(self, product):
        self.article = focused_article_evidence(product.evidence)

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
