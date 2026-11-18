"""Snapshot-backed catalogue lookup and multilingual candidate retrieval."""

from collections import Counter, defaultdict
import gzip
import json
from math import log
import re
import unicodedata


STOPWORDS = set(
    "de het een en van voor met in op of the a an and of for with to der die das den ein für mit "
    "und des du la le les un une pour avec et en".split()
)


def terms(value):
    normalized = unicodedata.normalize("NFKD", value.casefold())
    plain = "".join(char for char in normalized if not unicodedata.combining(char))
    return [word for word in re.findall(r"[^\W_]+", plain) if word not in STOPWORDS and len(word) > 1]


def features(text, fuzzy):
    words = terms(text)
    counts = Counter(word for word in words)
    if fuzzy:
        counts.update({f"~{word[i:i+4]}": 0.24
                       for word in words if len(word) >= 5 for i in range(len(word) - 3)})
    return counts


class Catalog:
    def __init__(self, path):
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            data = json.load(stream)
        self.version = data["version"]
        self.nodes = data["nodes"]
        self.languages = data["languages"]
        self.leaves = tuple(key for key in self.nodes if key.count("/") == 3)
        self.indexes = {}

    def labels(self, leaf, language):
        ids = leaf.split("/")
        return [self.nodes["/".join(ids[:depth])].get(language) for depth in range(1, 5)]

    def language(self, requested, leaf=None):
        requested = requested.lower()
        exact = [value for value in self.languages if value.lower() == requested]
        related = [value for value in self.languages if value.split("-")[0] == requested.split("-")[0]]
        for language in dict.fromkeys(exact + related + ["nl-NL"]):
            if leaf is None or all(self.labels(leaf, language)):
                return language
        return None

    def result(self, leaf, language):
        if leaf not in self.nodes or leaf.count("/") != 3:
            raise ValueError("Expected a known level-4 catalog path")
        result = {"DescriptionLanguage": language}
        for depth, (node, label) in enumerate(zip(leaf.split("/"), self.labels(leaf, language)), 1):
            if label is None:
                raise ValueError("Requested language lacks a catalog description")
            result[f"Classification{depth}Id"] = node
            result[f"Classification{depth}Description"] = label
        return result

    def build_index(self, fuzzy):
        index = defaultdict(list)
        for position, leaf in enumerate(self.leaves):
            document = Counter()
            for label in self.nodes[leaf].values():
                for token, value in features(label, fuzzy).items():
                    document[token] = max(document[token], value)
            parent = "/".join(leaf.split("/")[:-1])
            for label in self.nodes[parent].values():
                for token, value in features(label, fuzzy).items():
                    document[token] = max(document[token], 0.33 * value)
            for token, value in document.items():
                index[token].append((position, value))
        self.indexes[fuzzy] = {
            key: (postings, log(1 + (len(self.leaves) - len(postings) + 0.5) / (len(postings) + 0.5)))
            for key, postings in index.items()
        }

    def retrieve(self, text, limit, fuzzy=True):
        if fuzzy not in self.indexes:
            self.build_index(fuzzy)
        index = self.indexes[fuzzy]
        scores = Counter()
        for token, query_weight in features(text, fuzzy).items():
            if token not in index:
                continue
            postings, rarity = index[token]
            for position, weight in postings:
                scores[position] += weight * min(query_weight, 2) * rarity
        return [(self.leaves[position], score) for position, score in scores.most_common(limit)]
