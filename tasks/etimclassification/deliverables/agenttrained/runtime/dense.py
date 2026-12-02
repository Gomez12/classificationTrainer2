"""Retrieve and combine contrastive and lexical ETIM candidate rankings."""

from collections import Counter

import torch

from .decisions import CLASS_LIMIT, MAX_CLASS_LIMIT, MultiViewClassSearch, label


def query_text(evidence):
    return "Product description: " + evidence[:700]


def class_text(caption):
    return "ETIM product category: " + caption


def describe(entry, locale="en"):
    primary = label(entry, locale)
    english = label(entry, "en")
    return class_text(primary if primary == english else f"{primary} | {english}")


class DenseSearch:
    def __init__(self, model, catalogs, *, adapter=None, batch_size=112, stored_vectors=None):
        self.model = model
        self.vectors = {}
        self.adapter = adapter
        self.dtype = torch.bfloat16 if model.device.type == "cuda" else torch.float16
        model.model.eval()
        if stored_vectors is not None:
            for release, tables in catalogs.items():
                codes = list(tables["Class"])
                vectors = stored_vectors[release]
                if vectors.ndim != 2 or vectors.shape[0] != len(codes):
                    raise ValueError(f"Incompatible dense index for ETIM {release}")
                self.vectors[release] = vectors.to(self.dtype).to(model.device), codes
            return
        descriptions = {
            release: [(code, describe(entry)) for code, entry in catalog["Class"].items()]
            for release, catalog in catalogs.items()
        }
        captions = list(dict.fromkeys(caption for entries in descriptions.values() for _, caption in entries))
        positions = {caption: index for index, caption in enumerate(captions)}
        vector_batches = []
        with torch.inference_mode():
            for offset in range(0, len(captions), batch_size):
                vector_batches.append(self.embed(captions[offset:offset + batch_size]))
        vectors = torch.cat(vector_batches)
        for release, entries in descriptions.items():
            indices = torch.tensor([positions[caption] for _, caption in entries], device=vectors.device)
            self.vectors[release] = vectors.index_select(0, indices), [code for code, _ in entries]

    def embed(self, texts):
        from contextlib import nullcontext
        context = self.model.use_adapter(self.adapter) if self.adapter else nullcontext()
        with context:
            return self.model.embed(texts).to(self.dtype)

    def __call__(self, rank_inputs, limit=CLASS_LIMIT * 2):
        candidates = []
        self.model.model.eval()
        with torch.inference_mode():
            for offset in range(0, len(rank_inputs), 48):
                rows = rank_inputs[offset:offset + 48]
                queries = self.embed([query_text(evidence) for _, evidence in rows])
                for (release, _), query in zip(rows, queries, strict=True):
                    vectors, codes = self.vectors[release]
                    best = (vectors @ query).topk(min(limit, len(codes)))[1].tolist()
                    candidates.append([codes[index] for index in best])
        return candidates



def fuse_rankings(lexical, dense, limit=CLASS_LIMIT):
    ranks = Counter()
    for weight, menu in ((1.0, lexical), (.9, dense[:limit * 2])):
        for index, code in enumerate(menu, 1):
            ranks[code] += weight / (5 + index)
    return [code for code, _ in ranks.most_common(limit)]


def widen_rankings(baseline, lexical, semantic, limit):
    """Keep the original 64 choices available ahead of the expanded tail."""
    expanded = fuse_rankings(lexical, semantic, limit=limit)
    return list(dict.fromkeys([*baseline, *expanded]))[:limit]


class HybridSearch:
    def __init__(self, catalogs, dense_model, *, class_limit=CLASS_LIMIT, **dense_options):
        if not 1 <= class_limit <= MAX_CLASS_LIMIT:
            raise ValueError(f"Class limit must be between 1 and {MAX_CLASS_LIMIT}")
        self.class_limit = class_limit
        self.lexical = MultiViewClassSearch(catalogs)
        self.dense = DenseSearch(dense_model, catalogs, **dense_options)

    def lookup(self, release, evidence, translated=""):
        lexical = self.lexical.lookup(release, evidence, translated)
        dense, = self.dense([(release, evidence)])
        baseline = fuse_rankings(lexical, dense)
        if self.class_limit <= CLASS_LIMIT:
            return baseline[:self.class_limit]
        lexical_tail = self.lexical.lookup(release, evidence, translated, limit=self.class_limit)
        dense_tail, = self.dense([(release, evidence)], limit=self.class_limit * 2)
        return widen_rankings(baseline, lexical_tail, dense_tail, self.class_limit)
