"""Point the semantic model to literal product terms in each existing option."""

import json

from localized_catalog_options import original_paths
from role_retrieval import product_fields, words


class OptionEvidenceTerms:
    def __init__(self, model, enabled):
        self.model = model
        self.enabled = enabled

    def prepare(self, engine, product):
        self.engine, self.product = engine, product
        self.applied = 0

    def choose(self, conversation, count):
        if not self.enabled:
            return self.model.choose(conversation, count)
        message = conversation[-1]
        data = json.loads(message["content"])
        title, description, properties = product_fields(data["product"])
        title_words = set(words(title))
        detail_words = set(words(description + " " + properties))
        if not (title_words or detail_words):
            return self.model.choose(conversation, count)
        options = data["options"]
        paths = original_paths(self.engine, self.product, options, count)
        labels = [set(word for label in self.engine.catalog.nodes[path].values() for word in words(label)
                      if len(word) >= 4 and word.isalpha()) for path in paths]
        common = set.intersection(*labels)
        for entry, terms in zip(options, labels, strict=True):
            distinct = terms - common
            title_matches = sorted(distinct & title_words)[:5]
            detail_matches = sorted(distinct & detail_words)[:5]
            if title_matches or detail_matches:
                entry["literal_terms_in_article"] = {"name": title_matches, "details": detail_matches}
                self.applied += 1
        if not self.applied:
            return self.model.choose(conversation, count)
        content = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c").replace(">", "\\u003e")
        return self.model.choose([*conversation[:-1], {**message, "content": content}], count)
