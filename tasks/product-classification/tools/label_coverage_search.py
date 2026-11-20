"""Test how well distinctive catalog label terms are supported by article fields."""

from functools import lru_cache

from role_retrieval import product_fields, words
from xml_context_search import XMLContextSearch


LABEL_COVERAGE_MODES = {"label_coverage_blend", "label_coverage_reserve"}


class LabelCoverageSearch(XMLContextSearch):
    def __init__(self, catalog, lexical, mode):
        super().__init__(lexical, "xml_rank_article_fields")
        self.catalog, self.lexical, self.mode = catalog, lexical, mode
        self.labels = {
            leaf: [(tag.split("-", 1)[0], tuple(dict.fromkeys(words(label))))
                   for tag, label in catalog.nodes[leaf].items()]
            for leaf in catalog.leaves
        }

    def support(self, label, article, properties, locale, tag):
        if not label or label[0] not in article:
            return 0.0
        scores = [(self.lexical.index.get(token, (None, 1.0))[1],
                   1.0 if token in article else 0.8 if token in properties else 0.0)
                  for token in label]
        coverage = sum(rarity * strength for rarity, strength in scores) / sum(rarity for rarity, _ in scores)
        return coverage * (0.85 if locale not in {"und", tag} else 1.0)

    @lru_cache(maxsize=512)
    def views(self, product):
        original = super().retrieve_product(product, 48)
        names, descriptions, traits = product_fields(product.evidence)
        article_text = " ".join((names, descriptions)).strip()
        article = set(words(article_text))
        if len(article) < 2 or not original:
            return original, {}
        properties = set(words(traits))
        locale = product.language.split("-", 1)[0]
        independent = self.lexical.retrieve(article_text, 48, product.language)
        paths = dict(original + independent)
        supported = {leaf: max(self.support(tokens, article, properties, locale, tag)
                               for tag, tokens in self.labels[leaf]) for leaf in paths}
        return original, {leaf: value for leaf, value in supported.items() if value > 0}

    def retrieve_product(self, product, limit):
        original, support = self.views(product)
        if not support:
            return original[:limit]
        if self.mode == "label_coverage_blend":
            scores = dict(original)
            for leaf, value in support.items():
                scores[leaf] = scores.get(leaf, 0.0) + 0.32 * original[0][1] * value
            return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))[:limit]
        retained = original[:max(1, (3 * limit + 3) // 4)]
        known = {leaf for leaf, _ in retained}
        base_rank = {leaf: position for position, (leaf, _) in enumerate(original)}
        ranked = sorted(support, key=lambda leaf: (-support[leaf], base_rank.get(leaf, 48), leaf))
        additions = [(leaf, retained[-1][1] * (0.85 + 0.1 * support[leaf]))
                     for leaf in ranked if leaf not in known and support[leaf] >= 0.8]
        choices = dict(retained + additions)
        choices.update((leaf, score) for leaf, score in original if leaf not in choices)
        return list(choices.items())[:limit]
