"""Reserve a catalog option corroborated by weighted article and role rankings."""

from machine_function_search import MachineFunctionSearch
from role_retrieval import RoleRetrieval
from weighted_article_search import WeightedArticleSearch


CORROBORATED_ARTICLE_MODE = "corroborated_article_reserve"


class CorroboratedArticleSearch(MachineFunctionSearch):
    def __init__(self, catalog, lexical, role_search=None):
        super().__init__(catalog, lexical)
        self.weighted = WeightedArticleSearch(catalog, lexical, "weighted_article_sealed")
        self.role = role_search or RoleRetrieval(catalog, lexical, "role_chars")

    def retrieve_product(self, product, limit):
        baseline = super().retrieve_product(product, limit)
        if limit != 8 or len(baseline) != limit or self.query(product) or self.supported_leaf(product):
            return baseline
        incumbent = {path for path, _ in baseline}
        weighted = {path: rank for rank, (path, _) in
                    enumerate(self.weighted.retrieve_product(product, 4), 1)}
        roles = {path: rank for rank, (path, _) in
                 enumerate(self.role.retrieve(product.evidence, 4, product.language), 1)}
        alternatives = sorted((max(weighted[path], roles[path]), weighted[path] + roles[path], path)
                              for path in (weighted.keys() & roles.keys()) - incumbent)
        if not alternatives or (len(alternatives) > 1 and alternatives[0][:2] == alternatives[1][:2]):
            return baseline
        return [*baseline[:-1], (alternatives[0][2], baseline[-1][1])]
