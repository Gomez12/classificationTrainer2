"""Find exact material variants of a corroborated localized article name."""

from collections import defaultdict
from functools import lru_cache
import re

from article_kind_reserve import declared_kinds, related
from article_material_guard import MATERIAL_KEYS, materials
from catalog_qualifier_guard import UNCERTAIN
from machine_function_search import MachineFunctionSearch
from product_names import named_fields
from role_retrieval import words


MATERIAL_ROLE_MODES = {"declared_material_kind", "declared_material_description", "declared_material_alias", "declared_material_ancestor"}
BASIC_MATERIAL_NAMES = {
    "steel": {"steel", "acier", "stahl", "staal"},
    "stainless": {"stainless steel", "acier inoxydable", "inox", "acier inox", "edelstahl", "rvs", "roestvast staal"},
    "brass": {"brass", "laiton", "messing"},
    "aluminium": {"aluminium", "aluminum", "alu"},
    "copper": {"copper", "cuivre", "kupfer", "koper"},
    "wood": {"wood", "bois", "holz", "hout"},
    "cast iron": {"cast iron", "fonte", "gusseisen", "gietijzer"},
    "rubber": {"rubber", "caoutchouc", "gummi"},
}
CERTIFICATION = re.compile(r"\bskg(?:[ . ]*([*★]{1,3})|(3|2|1)[ -]?(?:star|ster))?", re.I)
MATERIAL_LABELS = MATERIAL_KEYS | {"materiel", "materia prima", "base material", "main material", "hoofdmateriaal"}


def material_field(evidence):
    declared = []
    for segment in evidence.split(" | "):
        key, separator, value = segment.partition(": ")
        if separator and MATERIAL_LABELS.intersection(words(key)):
            if not value.strip() or len(value) > 70 or UNCERTAIN.search(value.casefold()):
                return None
            declared.append(materials(value))
    if declared and len(declared[0]) == 1 and all(value == declared[0] for value in declared):
        return next(iter(declared[0]))
    return None


def starts_role(text, role):
    return len(text) >= len(role) and all(related(actual, formal) for actual, formal in zip(text, role))


class DeclaredMaterialSearch(MachineFunctionSearch):
    def __init__(self, catalog, lexical, mode):
        super().__init__(catalog, lexical)
        self.kind_required = mode != "declared_material_description"
        self.alias = mode in {"declared_material_alias", "declared_material_ancestor"}
        self.checked_ancestors = mode == "declared_material_ancestor"
        self.certifications = {}
        self.named_roles = defaultdict(set)
        self.by_material = defaultdict(list)
        for path in catalog.leaves:
            ancestor = path.split("/")
            certification = {match.group(0).lower().replace(" ", "").replace("★", "*")
                             for parent_depth in (2, 3)
                             for label in catalog.nodes["/".join(ancestor[:parent_depth])].values()
                             for match in CERTIFICATION.finditer(label)}
            if certification:
                self.certifications[path] = certification
            for label in catalog.nodes[path].values():
                role, separator, qualifier = label.partition(",")
                tokens = tuple(words(role))
                trait = materials(qualifier)
                if not (separator and tokens and len(trait) == 1):
                    continue
                material, = trait
                plain_qualifier = " ".join(words(qualifier))
                if self.alias and plain_qualifier not in BASIC_MATERIAL_NAMES.get(material, set()):
                    continue
                self.by_material[material].append((tokens, path))
                self.named_roles[path].add(tokens)

    @lru_cache(maxsize=1024)
    def candidate(self, evidence):
        material = material_field(evidence)
        titles, descriptions = named_fields(evidence)
        kinds = declared_kinds(evidence)
        if not material or len(titles) != 1 or not descriptions:
            return None
        if self.kind_required and len(kinds) != 1:
            return None
        title = words(next(iter(titles)))
        alternate = [words(value) for value in (kinds if self.kind_required else descriptions)]
        supported = defaultdict(set)
        for role, path in self.by_material[material]:
            if starts_role(title, role) and any(starts_role(tokens, role) for tokens in alternate):
                supported[len(role)].add(path)
        if not supported:
            return None
        options = supported[max(supported)]
        if self.checked_ancestors:
            observed = {match.group(0).lower().replace(" ", "").replace("★", "*")
                        for match in CERTIFICATION.finditer(" ".join(titles | descriptions | kinds))}
            eligible = {path for path in options if not self.certifications.get(path)}
            rated = {path for path in options if self.certifications.get(path, set()) & observed}
            options = rated or (eligible if not observed else set())
        if self.alias and len(options) > 1:
            article_terms = [words(value) for value in descriptions]
            options = {path for path in options if any(
                not starts_role(title, role)
                and any(starts_role(terms[index:], role) for terms in article_terms for index in range(len(terms)))
                for role in self.named_roles[path])}
        return next(iter(options)) if len(options) == 1 else None

    def retrieve_product(self, product, limit):
        baseline = super().retrieve_product(product, limit)
        if len(baseline) != limit or limit < 8 or self.query(product) or self.supported_leaf(product):
            return baseline
        path = self.candidate(product.evidence)
        if path is None or path in dict(baseline):
            return baseline
        return [*baseline[:-1], (path, baseline[-1][1])]
