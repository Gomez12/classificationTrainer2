"""Present authoritative catalog options in the language of the product."""

import json


DISPLAY_LANGUAGES = {"fr": "french", "de": "german"}


def original_paths(engine, product, options, count):
    if engine.series_search is not None:
        ranked = engine.series_search.retrieve_product(product, count)
    else:
        ranked = engine.search.retrieve(product.evidence, count, product.language)
    if len(ranked) != count or len(options) != count:
        raise ValueError("The option view requires the original candidate count")
    paths = [leaf for leaf, _ in ranked]
    for option, leaf in zip(options, paths, strict=True):
        if option["dutch"] != engine.catalog.labels(leaf, "nl-NL")[1:]:
            raise ValueError("The original candidate labels changed before presentation")
    return paths


class LocalizedCatalogOptions:
    def __init__(self, model):
        self.model = model
        self.applied = None

    def prepare(self, classifier, product):
        self.classifier = classifier
        self.product = product
        self.language = product.language.split("-", 1)[0].lower()
        self.applied = None

    def choose(self, conversation, count):
        if self.language not in DISPLAY_LANGUAGES:
            return self.model.choose(conversation, count)

        engine, product = self.classifier, self.product
        message = conversation[-1]
        payload = json.loads(message["content"])
        options = payload["options"]
        paths = original_paths(engine, product, options, count)
        field = DISPLAY_LANGUAGES[self.language]
        for index, (option, leaf) in enumerate(zip(options, paths, strict=True)):
            localized = engine.catalog.labels(leaf, self.language)[1:]
            if all(localized):
                options[index] = {"option": option["option"], field: localized, "english": option["english"]}
                self.applied = self.language
        if self.applied is None:
            return self.model.choose(conversation, count)
        content = json.dumps(payload, ensure_ascii=False).replace("<", "\\u003c").replace(">", "\\u003e")
        return self.model.choose([*conversation[:-1], {**message, "content": content}], count)


class FullCatalogOptions(LocalizedCatalogOptions):
    """Show complete available category paths in the article's locale."""

    def choose(self, conversation, count):
        message = conversation[-1]
        payload = json.loads(message["content"])
        options = payload["options"]
        engine, product = self.classifier, self.product
        paths = original_paths(engine, product, options, count)
        language = self.language if self.language in {"nl", "en", "fr", "de"} else "en"
        tag = "nl-NL" if language == "nl" else language
        name = {"nl": "dutch", "en": "english", **DISPLAY_LANGUAGES}[language]
        for option, leaf in zip(options, paths, strict=True):
            labels = engine.catalog.labels(leaf, tag)
            if all(labels):
                option[name] = labels
        self.applied = language
        content = json.dumps(payload, ensure_ascii=False).replace("<", "\u003c").replace(">", "\u003e")
        return self.model.choose([*conversation[:-1], {**message, "content": content}], count)
