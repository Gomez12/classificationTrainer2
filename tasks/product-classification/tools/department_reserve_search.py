"""Explore an unrepresented family inside a corroborated catalog department."""

from collections import defaultdict
from functools import lru_cache

from field_reserve_retrieval import selected_fields
from machine_function_search import MachineFunctionSearch
from role_retrieval import words


DEPARTMENT_RESERVE_MODE = "corroborated_department_reserve"


def department(path):
    return path.rsplit("/", 2)[0]


def strongest_departments(ranked):
    strongest = defaultdict(dict)
    median_limit = ranked[0][1] * 0.33 if ranked else 0
    for leaf, score in ranked:
        if score < median_limit:
            break
        family = leaf.rsplit("/", 1)[0]
        strongest[department(leaf)].setdefault(family, score)
    combined = [(area, sum(value * (1 if index == 0 else 0.25) for index, value in enumerate(
        sorted(families.values(), reverse=True)[:2]))) for area, families in strongest.items()]
    return sorted(combined, key=lambda item: (-item[1], item[0]))


class DepartmentReserveSearch(MachineFunctionSearch):
    def __init__(self, catalog, lexical):
        super().__init__(catalog, lexical)
        self.lexical = lexical

    @lru_cache(maxsize=512)
    def alternative(self, evidence, language, known_families):
        fields = selected_fields(evidence)
        title, description = fields.get("title", ""), fields.get("description", "")
        a, b = set(words(title)), set(words(description))
        if min(len(a), len(b)) < 2 or not a - b or not b - a:
            return None
        primary = self.lexical.retrieve(title, 48, language)
        detail = self.lexical.retrieve(description, 48, language)
        by_name, by_detail = map(strongest_departments, (primary, detail))
        if not by_name or not by_detail or by_name[0][0] != by_detail[0][0]:
            return None
        agreed = by_name[0][0]
        if any(len(pool) > 1 and pool[0][1] < pool[1][1] * 1.1 for pool in (by_name, by_detail)):
            return None
        votes = defaultdict(float)
        for order in (primary, detail):
            for rank, (leaf, _) in enumerate(order, 1):
                if department(leaf) == agreed and leaf.rsplit("/", 1)[0] not in known_families:
                    votes[leaf] += 1 / (6 + rank)
        return min(votes, key=lambda path: (-votes[path], path)) if votes else None

    def retrieve_product(self, product, limit):
        original = super().retrieve_product(product, limit)
        if len(original) != limit or limit < 8 or self.query(product) or self.supported_leaf(product):
            return original
        families = tuple(sorted({leaf.rsplit("/", 1)[0] for leaf, _ in original}))
        proposed = self.alternative(product.evidence, product.language, families)
        return [*original[:-1], (proposed, original[-1][1])] if proposed else original
