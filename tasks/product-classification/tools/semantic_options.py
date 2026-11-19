"""A compact alternative to the standard multilingual LFM3 option prompt."""

import json


class CompactOptions:
    def __init__(self, model, explicit_abstention=False):
        self.model = model
        self.explicit_abstention = explicit_abstention

    def choose(self, conversation, count):
        payload = json.loads(conversation[-1]["content"])
        options = payload["options"]
        if len(options) != count:
            raise ValueError("The model request has the wrong number of options")
        descriptions = {}
        for entry in options:
            dutch = " / ".join(label for label in reversed(entry["dutch"]) if label)
            english = " / ".join(label for label in reversed(entry["english"]) if label)
            descriptions[entry["option"]] = f"{dutch} | {english}" if english and english != dutch else dutch
        if self.explicit_abstention:
            descriptions["X"] = "No supported class due to insufficient, conflicting or unrelated evidence"
        compact = json.dumps({"product": payload["product"], "options": descriptions},
                             ensure_ascii=False, separators=(",", ":"))
        compact = compact.replace("<", "\\u003c").replace(">", "\\u003e")
        return self.model.choose([*conversation[:-1], {**conversation[-1], "content": compact}], count)
