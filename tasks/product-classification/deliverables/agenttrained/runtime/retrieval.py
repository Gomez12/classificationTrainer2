"""Multilingual lexical shortlist with bounded edit and compound matching."""

from collections import Counter, defaultdict
from functools import lru_cache
from itertools import islice
from math import log
import re

from .catalog import terms


FIELD_NAMES = {"description", "omschrijving", "beschreibung", "omschrijvingartikel", "name",
               "naam", "bezeichnung", "designation", "désignation", "text", "value", "details"}
UNITS = {"mm", "cm", "kg", "inch", "gram", "meter", "metre", "metres", "diameter"}


def deletion_keys(token):
    return {token, *(token[:index] + token[index + 1:] for index in range(len(token)))}


def shingles(token):
    return {token[index:index + 4] for index in range(len(token) - 3)}


def evidence_terms(text):
    chunks = []
    for chunk in text.split(" | "):
        field, separator, value = chunk.partition(": ")
        chunks.append(value if separator and field.casefold() in FIELD_NAMES else chunk)
    return dict.fromkeys(word for word in terms(" ".join(chunks))
                         if word not in UNITS and not word.isdecimal())


class ProductSearch:
    def __init__(self, catalog):
        self.leaves = catalog.leaves
        postings = defaultdict(list)
        for position, path in enumerate(self.leaves):
            parent = path.rsplit("/", 1)[0]
            for language, description in catalog.nodes[path].items():
                leaves = list(dict.fromkeys(terms(description)))
                context = terms(catalog.nodes[parent].get(language, ""))
                length_factor = 1 / (0.75 + 0.05 * len(leaves))
                weights = {token: 0.28 for token in context}
                weights.update({token: length_factor for token in leaves})
                if leaves:
                    weights[leaves[0]] *= 1.22
                for token, weight in weights.items():
                    postings[token].append((position, language, weight))
        size = len(self.leaves)
        self.index = {
            token: (values, min(4.5, log(1 + size / len({position for position, _, _ in values}))))
            for token, values in postings.items()
        }
        self.deletions = defaultdict(set)
        self.grams = defaultdict(set)
        for token in self.index:
            if len(token) >= 5:
                for key in deletion_keys(token):
                    self.deletions[key].add(token)
                for gram in shingles(token):
                    self.grams[gram].add(token)

    @lru_cache(maxsize=2048)
    def variants(self, token):
        if len(token) < 5:
            return ()
        matches = {
            word: 0.79 for key in deletion_keys(token)
            for word in self.deletions.get(key, ()) if word != token
        }
        query = shingles(token)
        common = Counter(word for gram in query for word in self.grams.get(gram, ()))
        for word, count in common.most_common(70):
            if word == token:
                continue
            overlap = 2 * count / (len(query) + len(shingles(word)))
            compound = len(word) >= 6 and len(token) >= 6 and (word.startswith(token) or token.startswith(word))
            if overlap >= 0.55 or compound:
                score = 0.76 if compound else 0.64 * overlap
                matches[word] = max(score, matches.get(word, 0))
        return tuple(islice(sorted(matches.items(), key=lambda pair: (-pair[1], pair[0])), 18))

    def retrieve(self, evidence, limit, language):
        query = evidence_terms(evidence)
        scores = Counter()
        for token in query:
            weighted = {}
            exact = [(token, 1)] if token in self.index else []
            for term, strength in [*exact, *self.variants(token)]:
                postings, rarity = self.index[term]
                for position, tag, weight in postings:
                    key = position, tag
                    proximity = 1.10 if tag.split("-")[0] == language.split("-")[0] else 1.0
                    score = strength * weight * rarity * proximity
                    weighted[key] = max(score, weighted.get(key, 0.0))
            scores.update(weighted)
        best = {}
        for (position, _), value in scores.items():
            best[position] = max(value, best.get(position, 0.0))
        ranked = sorted(best.items(), key=lambda pair: (-pair[1], pair[0]))[:limit]
        return [(self.leaves[position], score) for position, score in ranked]
