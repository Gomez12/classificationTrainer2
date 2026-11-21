"""Nominate one candidate with support from independent XML evidence fields."""

from collections import Counter
from functools import lru_cache

from product_names import DESCRIPTION_FIELDS, TITLE_FIELDS, named_fields
from xml_context_evidence import METADATA, NUMBERED_SPECIFICATION, has_distinct_xml_article
from xml_context_search import XMLContextSearch


GROUP_CORROBORATION_MODES = {"xml_group_leaf_agreement", "xml_group_family_agreement"}


def group_and_article(evidence):
    names, descriptions = named_fields(evidence)
    if len(names) != 1 or not descriptions or names & descriptions:
        return None
    article = []
    for part in evidence.split(" | "):
        key, separator, text = part.partition(": ")
        field = key.casefold().strip()
        if separator and text and (field in DESCRIPTION_FIELDS or
                                  (field not in TITLE_FIELDS | METADATA
                                   and not NUMBERED_SPECIFICATION.fullmatch(field))):
            article.append(part)
    group, = names
    return group, " | ".join(article)


def family(path):
    return path.rsplit("/", 1)[0]


class GroupCorroborationSearch(XMLContextSearch):
    def __init__(self, lexical, mode):
        super().__init__(lexical, "xml_rank_article_fields")
        self.lexical = lexical
        self.accept_family = mode == "xml_group_family_agreement"

    @lru_cache(maxsize=512)
    def ranking_views(self, product):
        ranked = super().retrieve_product(product, 48)
        if len(ranked) < 8 or not has_distinct_xml_article(product):
            return ranked, (), ()
        fields = group_and_article(product.evidence)
        if not fields:
            return ranked, (), ()
        group, article = fields
        group_rank = self.lexical.retrieve(group, 5, product.language)
        article_rank = self.focused.retrieve(article, 24, product.language)
        return ranked, group_rank, article_rank

    def retrieve_product(self, product, limit):
        ranked, group_rank, article_rank = self.ranking_views(product)
        if limit < 8 or not group_rank or not article_rank:
            return ranked[:limit]
        candidate, score = group_rank[0]
        if any(leaf == candidate for leaf, _ in ranked[:8]):
            return ranked[:limit]
        strong_others = [(leaf, rank_score) for leaf, rank_score in group_rank[1:]
                         if rank_score >= 0.9 * score]
        if any(family(leaf) != family(candidate) for leaf, _ in strong_others):
            return ranked[:limit]
        article_paths = [leaf for leaf, _ in article_rank]
        direct = candidate in article_paths
        support = Counter(family(leaf) for leaf in article_paths[:8])
        sibling = (self.accept_family and support[family(candidate)] >= 2
                   and all(family(leaf) != family(candidate) for leaf, _ in strong_others))
        if not (direct or sibling):
            return ranked[:limit]
        ordered = [leaf for leaf, _ in ranked if leaf != candidate]
        ordered.insert(7, candidate)
        return [(leaf, score) for leaf, (_, score) in zip(ordered, ranked)][:limit]
