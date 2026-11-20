"""Make catalog hierarchy explicit when multiple options share a leaf name."""

from collections import Counter
import json

from localized_catalog_options import original_paths


def repeated_names(labels):
    counts = Counter((name or "").strip().casefold() for name in labels)
    return {name for name, amount in counts.items() if name and amount > 1}


def affects_candidates(catalog, paths):
    return bool(repeated_names(catalog.nodes[path].get("nl-NL") for path in paths))


class RepeatedLeafOptions:
    def __init__(self, model):
        self.model = model
        self.applied = False

    def prepare(self, engine, product):
        self.engine, self.product = engine, product
        self.applied = False

    def choose(self, conversation, count):
        message = conversation[-1]
        payload = json.loads(message["content"])
        options = payload["options"]
        repeated = repeated_names(option["dutch"][-1] for option in options)
        if not repeated:
            return self.model.choose(conversation, count)
        paths = original_paths(self.engine, self.product, options, count)
        for option, leaf in zip(options, paths, strict=True):
            name = (option["dutch"][-1] or "").strip().casefold()
            if name not in repeated:
                continue
            branch, department, family, _ = self.engine.catalog.labels(leaf, "nl-NL")
            option["catalog_scope"] = {"branch": branch, "department": department, "family": family}
            self.applied = True
        content = json.dumps(payload, ensure_ascii=False).replace("<", "\\u003c").replace(">", "\\u003e")
        return self.model.choose([*conversation[:-1], {**message, "content": content}], count)
