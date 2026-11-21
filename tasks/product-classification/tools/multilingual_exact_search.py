"""Test whether independent exact words across catalog languages recover missed leaves."""

from collections import defaultdict

from machine_function_search import MachineFunctionSearch
from product_names import named_fields
from role_retrieval import words


MULTILINGUAL_EXACT_MODES = {"multilingual_exact_one": 1, "multilingual_exact_two": 2}


class MultilingualExactSearch(MachineFunctionSearch):
    def __init__(self, catalog, lexical, mode):
        super().__init__(catalog, lexical)
        self.slots = MULTILINGUAL_EXACT_MODES[mode]

    def additions(self, evidence, known, minimum_rarity=2.5):
        names, descriptions = named_fields(evidence)
        if len(names) != 1 or not descriptions:
            return []
        name, = names
        title_words = set(words(name)[:12])
        detail_words = {token for description in descriptions for token in words(description)[:20]}
        matches = defaultdict(dict)
        for token in sorted(title_words | detail_words):
            if len(token) < 4 or not token.isalpha() or token not in self.lexical.index:
                continue
            postings, rarity = self.lexical.index[token]
            if rarity < minimum_rarity:
                continue
            for position, tag, weight in postings:
                path = self.lexical.leaves[position]
                if weight > 0.75 and path not in known:
                    score, tags = matches[path].get(token, (0.0, set()))
                    matches[path][token] = (max(score, rarity * weight), tags | {tag})
        ranked = []
        for path, tokens in matches.items():
            if len(tokens) < 2 or not (tokens.keys() & title_words and tokens.keys() & (detail_words - title_words)):
                continue
            languages = [tags for _, tags in tokens.values()]
            if set.intersection(*languages):
                continue
            ranked.append((path, sum(score for score, _ in tokens.values())))
        return sorted(ranked, key=lambda pair: (-pair[1], pair[0]))

    def retrieve_product(self, product, limit):
        original = super().retrieve_product(product, limit)
        if len(original) != limit or limit < 8 or self.query(product) or self.supported_leaf(product):
            return original
        known = {leaf for leaf, _ in original}
        additions = self.additions(product.evidence, known)[:self.slots]
        if not additions:
            return original
        tail = original[-len(additions):]
        return original[:-len(additions)] + [(leaf, score) for (leaf, _), (_, score) in zip(additions, tail)]
