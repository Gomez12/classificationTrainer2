"""Retrieve and combine contrastive and lexical ETIM candidate rankings."""

from collections import Counter

import torch

from .decisions import CLASS_LIMIT, MultiViewClassSearch, label


def query_text(evidence):
    return "Product description: " + evidence[:700]


def class_text(caption):
    return "ETIM product category: " + caption


def describe(entry, locale="en"):
    primary = label(entry, locale)
    english = label(entry, "en")
    return class_text(primary if primary == english else f"{primary} | {english}")


class DenseSearch:
    def __init__(self, model, catalogs):
        self.model = model
        self.vectors = {}
        model.model.eval()
        descriptions = {
            release: [(code, describe(entry)) for code, entry in catalog["Class"].items()]
            for release, catalog in catalogs.items()
        }
        captions = list(dict.fromkeys(caption for entries in descriptions.values() for _, caption in entries))
        positions = {caption: index for index, caption in enumerate(captions)}
        vector_batches = []
        with torch.inference_mode():
            for offset in range(0, len(captions), 112):
                vector_batches.append(model.embed(captions[offset:offset + 112]).to(torch.bfloat16))
        vectors = torch.cat(vector_batches)
        for release, entries in descriptions.items():
            indices = torch.tensor([positions[caption] for _, caption in entries], device=vectors.device)
            self.vectors[release] = vectors.index_select(0, indices), [code for code, _ in entries]

    def __call__(self, rank_inputs, limit=CLASS_LIMIT * 2):
        candidates = []
        self.model.model.eval()
        with torch.inference_mode():
            for offset in range(0, len(rank_inputs), 48):
                rows = rank_inputs[offset:offset + 48]
                queries = self.model.embed([query_text(evidence) for _, evidence in rows]).to(torch.bfloat16)
                for (release, _), query in zip(rows, queries, strict=True):
                    vectors, codes = self.vectors[release]
                    best = (vectors @ query).topk(min(limit, len(codes)))[1].tolist()
                    candidates.append([codes[index] for index in best])
        return candidates



def fuse_rankings(lexical, dense):
    ranks = Counter()
    for weight, menu in ((1.0, lexical), (.9, dense[:CLASS_LIMIT * 2])):
        for index, code in enumerate(menu, 1):
            ranks[code] += weight / (5 + index)
    return [code for code, _ in ranks.most_common(CLASS_LIMIT)]


class HybridSearch:
    def __init__(self, catalogs, dense_model):
        self.lexical = MultiViewClassSearch(catalogs)
        self.dense = DenseSearch(dense_model, catalogs)

    def lookup(self, release, evidence, translated=""):
        lexical = self.lexical.lookup(release, evidence, translated)
        dense, = self.dense([(release, evidence)])
        return fuse_rankings(lexical, dense)
