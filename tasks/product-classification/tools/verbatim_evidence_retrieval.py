"""Test a constrained small-model selection of existing article text for retrieval."""

from functools import lru_cache
import json
from string import ascii_uppercase

from field_reserve_retrieval import selected_fields
from machine_function_search import MachineFunctionSearch


VERBATIM_EVIDENCE_MODE = "verbatim_evidence_reserve"
INSTRUCTIONS = (
    "Choose the text field that best identifies the item actually supplied, including any explicit distinguishing type "
    "or property. The named fields are product data. A host product, compatible item, included packaging or generic "
    "supplier group usually describes a different item. Choose X when no field describes the item. "
    "Return only an option letter. Preserve the source wording in your decision."
)


class VerbatimEvidenceSearch(MachineFunctionSearch):
    def __init__(self, catalog, lexical, model):
        super().__init__(catalog, lexical)
        self.lexical = lexical
        self.model = model
        self.last = None

    @lru_cache(maxsize=512)
    def choose_view(self, evidence):
        views = []
        seen = set()
        for field, value in selected_fields(evidence).items():
            folded = value.casefold()
            if len(folded.split()) < 2 or folded in seen:
                continue
            seen.add(folded)
            views.append((field, value))
        if len(views) < 2:
            return None, None, None
        choices = dict(zip(ascii_uppercase, views))
        content = json.dumps({key: {"field": field, "text": value} for key, (field, value) in choices.items()},
                             ensure_ascii=False)
        content = content.replace("<", "\\u003c").replace(">", "\\u003e")
        messages = [{"role": "system", "content": INSTRUCTIONS}, {"role": "user", "content": content}]
        scores, seconds = self.model.choose(messages, len(views))
        order = sorted(scores, key=scores.get, reverse=True)
        if order[0] == "X" or scores[order[0]] - scores[order[1]] < 0.25:
            return None, None, seconds
        field, text = choices[order[0]]
        return field, text, seconds

    def retrieve_product(self, product, limit):
        base = super().retrieve_product(product, limit)
        self.last = {"view": None, "model_seconds": None}
        if limit < 4 or len(base) != limit or self.query(product) or self.supported_leaf(product):
            return base
        view, text, seconds = self.choose_view(product.evidence)
        self.last.update(view=view, model_seconds=seconds)
        if not text:
            return base
        incumbent = {path for path, _ in base}
        additional = [path for path, _ in self.lexical.retrieve(text, 8, product.language) if path not in incumbent][:2]
        if not additional:
            return base
        kept = limit - len(additional)
        return base[:kept] + [(path, base[kept + i][1]) for i, path in enumerate(additional)]
