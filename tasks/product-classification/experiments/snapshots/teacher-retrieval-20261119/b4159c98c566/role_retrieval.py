"""Match the sold article to multilingual catalog labels using bounded text fields."""

from collections import Counter, defaultdict
from functools import lru_cache
from math import log, sqrt
import re
from unicodedata import normalize

from catalog_retrieval import REFERENCE_FIELDS
from product_names import DESCRIPTION_FIELDS, TITLE_FIELDS


ROLE_MODES = {"role_chars", "role_chars_fused", "role_chars_reserve"}
ATTRIBUTES = {
    "material", "materiaal", "werkstoff", "matière", "type", "vorm", "form", "afwerking", "finish",
    "norm", "standard", "montage", "installation", "aandrijving", "power source", "uitvoering",
    "profile", "profiel", "samenstelling", "composition", "bevestigingswijze",
}
STOP = set("een het de van met voor en of op in aan to a the for and with or der die das mit und für avec pour le la les de".split())


def words(value):
    text = "".join(c for c in normalize("NFKD", value.casefold()) if not 0x300 <= ord(c) <= 0x36f)
    return [word for word in re.findall(r"[^\W_]+", text) if len(word) > 1 and word not in STOP]


def features(value, limit):
    tokens = words(value)[:limit]
    result = {f"w:{token}": 1.0 for token in tokens}
    for token in tokens:
        padded = f"^{token}$"
        for i in range(len(padded) - 2):
            result[f"g:{padded[i:i+3]}"] = 0.38
    for left, right in zip(tokens, tokens[1:]):
        result[f"p:{left} {right}"] = 0.8
    return result


def product_fields(evidence):
    names, descriptions, traits = [], [], []
    for part in evidence.split(" | "):
        key, separator, value = part.partition(": ")
        label = key.casefold()
        if not separator:
            descriptions.append(part[:360])
        elif label in TITLE_FIELDS:
            names.append(value[:160])
        elif label in DESCRIPTION_FIELDS:
            descriptions.append(value[:360])
        elif label not in REFERENCE_FIELDS and label in ATTRIBUTES:
            traits.append(value[:100])
    return tuple(" ".join(dict.fromkeys(group)) for group in (names, descriptions, traits))


class RoleRetrieval:
    def __init__(self, catalog, lexical, mode):
        self.catalog, self.lexical, self.mode = catalog, lexical, mode
        self.documents = []
        postings = defaultdict(list)
        for path in catalog.leaves:
            for language, label in catalog.nodes[path].items():
                terms = features(label, 30)
                for key, value in features(catalog.nodes[path.rsplit("/", 1)[0]].get(language, ""), 16).items():
                    terms.setdefault(key, value * 0.23)
                if not terms:
                    continue
                doc = len(self.documents)
                self.documents.append((path, language, terms))
                for key, value in terms.items():
                    postings[key].append((doc, value))
        size = len(self.documents)
        self.index = {key: (min(5.5, log(1 + size / len(rows))), rows) for key, rows in postings.items()}
        self.norms = [sqrt(sum(self.index[key][0] * value * value for key, value in terms.items()))
                      for _, _, terms in self.documents]
        self.documents = [(path, language.split("-")[0]) for path, language, _ in self.documents]

    @lru_cache(maxsize=2048)
    def rank(self, evidence, language):
        name, description, traits = product_fields(evidence)
        query = {}
        for field, limit, weight in ((name, 22, 1.0), (description, 35, 0.55 if name else 1.0),
                                     (traits, 16, 0.42)):
            for key, value in features(field, limit).items():
                query[key] = max(query.get(key, 0), weight * value)
        scores = Counter()
        for key, weight in query.items():
            if key in self.index:
                rarity, postings = self.index[key]
                for doc, value in postings:
                    scores[doc] += weight * rarity * value
        best = {}
        language = language.split("-")[0]
        for doc, value in scores.items():
            path, tag = self.documents[doc]
            score = value / self.norms[doc] * (1.08 if tag == language else 1)
            best[path] = max(best.get(path, 0), score)
        return sorted(best.items(), key=lambda pair: (-pair[1], pair[0]))[:72]

    def retrieve(self, evidence, limit, language):
        if self.mode == "role_chars_reserve":
            return self.reserve(evidence, limit, language)
        rank = self.rank(evidence, language)
        if self.mode == "role_chars":
            return rank[:limit] if rank else self.lexical.retrieve(evidence, limit, language)
        baseline = self.lexical.retrieve(evidence, max(limit * 3, 48), language)
        if not rank or not baseline:
            return (baseline or rank)[:limit]
        first, second = dict(baseline), dict(rank)
        peak, alt_peak = baseline[0][1], rank[0][1]
        scores = {path: 0.48 * first.get(path, 0) + 0.52 * peak * second.get(path, 0) / alt_peak
                  for path in first.keys() | second.keys()}
        return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))[:limit]

    def reserve(self, evidence, limit, language):
        protected = min(8, limit)
        baseline = self.lexical.retrieve(evidence, protected, language)
        if len(baseline) < protected or protected == limit:
            return self.lexical.retrieve(evidence, limit, language)
        known = {path for path, _ in baseline}
        candidates = self.rank(evidence, language)
        if not candidates:
            return self.lexical.retrieve(evidence, limit, language)
        ceiling = baseline[-1][1]
        peak = candidates[0][1]
        extra = [(path, ceiling * score / peak) for path, score in candidates if path not in known]
        return baseline + extra[:limit - protected]
