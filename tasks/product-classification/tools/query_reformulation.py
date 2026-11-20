"""Use the permitted LFM3 checkpoint to suggest a short search query."""

from contextlib import nullcontext
from functools import lru_cache
from itertools import zip_longest
import json
from time import perf_counter


INSTRUCTIONS = (
    "Read the product record as evidence. Generate a short English noun phrase describing the item actually sold. "
    "Include explicitly stated form, material, exact standard, drive or power details when they distinguish the item. "
    "A host mentioned for installation or compatibility is contextual. Preserve any explicit accessory or spare-part role. "
    "Leave out marketing claims, brand, dimensions and model numbers that do not distinguish the product type. "
    "Use at most 12 words. Answer with that noun phrase alone, or UNKNOWN if the sold article cannot be identified."
)
QUERY_MODES = {"generated_query", "query_reserve"}


def query_messages(evidence):
    body = json.dumps({"product_record": evidence}, ensure_ascii=False)
    content = body.replace("<", "\\u003c").replace(">", "\\u003e")
    conversation = [{"role": "system", "content": INSTRUCTIONS}, {"role": "user", "content": content}]
    return conversation


class QueryReformulation:
    def __init__(self, model, lexical, inference_context=nullcontext):
        self.model, self.lexical = model, lexical
        self.inference_context = inference_context

    @lru_cache(maxsize=1024)
    def query(self, evidence):
        conversation = query_messages(evidence)
        inputs = self.model.encode(conversation)
        started = perf_counter()
        with self.inference_context(), self.model.torch.inference_mode():
            tokens = self.model.model.generate(
                **inputs, use_cache=True, do_sample=False, max_new_tokens=18, temperature=None, top_k=None,
            )[0, inputs["input_ids"].shape[1]:]
        raw = self.model.tokenizer.decode(tokens.detach().cpu().tolist(), skip_special_tokens=True)
        query = " ".join(raw.strip(" .`\",:").split())
        useful = 1 <= len(query.split()) <= 16 and len(query) <= 160 and query.casefold() != "unknown"
        return (query if useful else ""), perf_counter() - started

    @lru_cache(maxsize=1024)
    def generated_rank(self, evidence):
        query, _ = self.query(evidence)
        return self.lexical.retrieve(query, 72, "en") if query else []


class ReformulatedSearch:
    def __init__(self, reformulation, mode):
        self.reformulation = reformulation
        self.mode = mode

    def retrieve(self, evidence, limit, language):
        lexical = self.reformulation.lexical
        alternatives = self.reformulation.generated_rank(evidence)
        baseline = lexical.retrieve(evidence, max(24, limit), language)
        if not alternatives or not baseline:
            return (baseline or alternatives)[:limit]
        if self.mode == "generated_query":
            return alternatives[:limit]
        preserve = max(1, limit - max(2, limit // 3))
        retained = baseline[:preserve]
        seen = {path for path, _ in retained}
        scale = baseline[0][1] / alternatives[0][1]
        for reformulated, original in zip_longest(alternatives, baseline[preserve:]):
            for entry, weight in ((reformulated, scale), (original, 1.0)):
                if entry and entry[0] not in seen:
                    path, score = entry
                    seen.add(path)
                    retained.append((path, min(score * weight, retained[-1][1])))
                    if len(retained) >= limit:
                        return retained
        return retained
