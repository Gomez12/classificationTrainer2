"""Build shortlists using names as evidence of the article being sold."""

import re

from .retrieval import evidence_terms


TITLE_FIELDS = {"description", "omschrijving", "name", "naam", "articlename", "productname", "title"}
CONTEXT_FIELDS = {"kind", "type"}


def title_evidence(evidence):
    titles, descriptors, context = [], [], []
    for chunk in evidence.split(" | "):
        field, separator, value = chunk.partition(": ")
        field = field.casefold()
        if separator and field in TITLE_FIELDS:
            titles.append(value[:240])
        elif separator and field in CONTEXT_FIELDS:
            descriptors.append(value[:90])
        else:
            context.append(chunk)
    return titles, descriptors, context


def leaf_head(label):
    return re.split(r",|[()]|\b(?:voor|met|with|for|für|pour|avec)\b", label, maxsplit=1, flags=re.I)[0]


class TitleSearch:
    def __init__(self, catalog, base, required_head=False):
        self.catalog = catalog
        self.base = base
        self.required_head = required_head

    def retrieve(self, evidence, limit, language):
        titles, descriptors, context = title_evidence(evidence)
        if not titles or not (descriptors or context):
            return self.base.retrieve(evidence, limit, language)
        primary = " ".join(titles + descriptors)
        shortlist = self.base.retrieve(primary, max(32, 4 * limit), language)
        if not shortlist:
            return self.base.retrieve(evidence, limit, language) if not self.required_head else []
        full = dict(self.base.retrieve(evidence, max(40, 5 * limit), language))
        terms = evidence_terms(primary)
        rank = []
        for leaf, title_score in shortlist:
            supported = any(terms.keys() & evidence_terms(leaf_head(label)).keys()
                            for label in self.catalog.nodes[leaf].values())
            if self.required_head and not supported:
                continue
            score = title_score + min(0.25 * title_score, 0.18 * full.get(leaf, 0))
            if supported:
                score += min(3.0, 0.26 * title_score)
            rank.append((leaf, score))
        return sorted(rank, key=lambda row: (-row[1], row[0]))[:limit]
