"""Capture the lexical ranks and unmodified LFM3 scores in one comparison."""

import json


class ScoringTrace:
    def __init__(self, search, model, source_language_catalog=None):
        self.search, self.model = search, model
        self.source_language_catalog = source_language_catalog
        self.ranked = []
        self.language = "und"
        self.last = None

    def retrieve(self, evidence, limit, language):
        self.ranked = self.search.retrieve(evidence, limit, language)
        self.language = language.split("-", 1)[0]
        return self.ranked

    def choose(self, conversation, count):
        if count != len(self.ranked):
            raise ValueError("Traced shortlist and model request have different lengths")
        if self.source_language_catalog is not None and self.language in {"fr", "de"}:
            payload = json.loads(conversation[-1]["content"])
            for entry, (path, _) in zip(payload["options"], self.ranked, strict=True):
                entry[self.language] = self.source_language_catalog.labels(path, self.language)[2:]
            encoded = json.dumps(payload, ensure_ascii=False).replace("<", "\\u003c").replace(">", "\\u003e")
            conversation = [*conversation[:-1], {**conversation[-1], "content": encoded}]
        scores, time = self.model.choose(conversation, count)
        self.last = {"retrieval_scores": self.ranked.copy(), "raw_scores": scores.copy()}
        return scores, time
