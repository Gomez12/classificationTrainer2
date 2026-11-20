"""Compare semantic choices with distinct XML article evidence."""

import json

from xml_context_evidence import NUMBERED_SPECIFICATION, evidence_structure


class XMLContextOptions:
    """Ignore numbered group fields when articles have distinct descriptions."""

    def __init__(self, model):
        self.model = model
        self.applied = False
        self.eligible = False

    def prepare(self, product):
        self.applied = False
        source = product.source.rsplit("!", 1)[-1].casefold()
        numbered, _, distinct, _ = evidence_structure(product.evidence)
        self.eligible = bool(not product.reason and source.endswith(".xml") and numbered and distinct)

    def choose(self, conversation, count):
        if not self.eligible:
            return self.model.choose(conversation, count)
        data = json.loads(conversation[-1]["content"])
        if len(data["options"]) != count or not isinstance(data["product"], str):
            raise ValueError("The XML context filter requires the original ordered options")
        selected = []
        for part in data["product"].split(" | "):
            label = part.partition(": ")[0].strip().casefold()
            if NUMBERED_SPECIFICATION.fullmatch(label):
                self.applied = True
            else:
                selected.append(part)
        data["product"] = " | ".join(selected)
        content = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
        content = content.replace("<", "\\u003c").replace(">", "\\u003e")
        return self.model.choose([*conversation[:-1], {**conversation[-1], "content": content}], count)
