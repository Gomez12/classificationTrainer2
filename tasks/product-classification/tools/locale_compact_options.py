"""Present the same catalog choices once in a supported article locale."""

import json

from localized_catalog_options import original_paths


class LocaleCompactOptions:
    def __init__(self, model, include_abstention=True):
        self.model = model
        self.include_abstention = include_abstention
        self.before_characters = 0
        self.after_characters = 0
        self.calls = 0

    def prepare(self, engine, product):
        self.engine = engine
        self.product = product

    def choose(self, conversation, count):
        message = conversation[-1]
        request = json.loads(message["content"])
        original = request["options"]
        engine, product = self.engine, self.product
        paths = original_paths(engine, product, original, count)
        language = product.language.split("-", 1)[0].lower()
        tag = "nl-NL" if language not in {"en", "fr", "de"} else language
        labels = {}
        for option, leaf in zip(original, paths, strict=True):
            localized = engine.catalog.labels(leaf, tag)[1:]
            if not all(localized):
                localized = engine.catalog.labels(leaf, "nl-NL")[1:]
            labels[option["option"]] = " / ".join(reversed(localized))
        if self.include_abstention:
            labels["X"] = "Insufficient, conflicting or unrelated product evidence"
        compact = json.dumps({"product": request["product"], "options": labels},
                             ensure_ascii=False, separators=(",", ":"))
        compact = compact.replace("<", "\\u003c").replace(">", "\\u003e")
        self.before_characters += len(message["content"])
        self.after_characters += len(compact)
        self.calls += 1
        return self.model.choose([*conversation[:-1], {**message, "content": compact}], count)
