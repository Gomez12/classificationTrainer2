"""Capture the lexical ranks and unmodified LFM3 scores in one comparison."""


class ScoringTrace:
    def __init__(self, search, model):
        self.search, self.model = search, model
        self.ranked = []
        self.last = None

    def retrieve(self, evidence, limit, language):
        self.ranked = self.search.retrieve(evidence, limit, language)
        return self.ranked

    def choose(self, conversation, count):
        if count != len(self.ranked):
            raise ValueError("Traced shortlist and model request have different lengths")
        scores, time = self.model.choose(conversation, count)
        self.last = {"retrieval_scores": self.ranked.copy(), "raw_scores": scores.copy()}
        return scores, time
