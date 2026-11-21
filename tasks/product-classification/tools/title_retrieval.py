"""Compare primary article names with the full normalized product evidence."""

from itertools import zip_longest

from article_field_retrieval import ARTICLE_FIELD_MODES, ArticleFieldSearch
from article_kind_reserve import ARTICLE_KIND_MODES, ArticleKindReserve
from article_role_fusion import ARTICLE_ROLE_RESERVES, ArticleRoleFusion
from article_series_policy import SEARCH_MODE, ArticleSeriesSearch
from catalog_alias_search import ALIAS_SEARCH_MODES, CatalogAliasSearch
from catalog_ancestor_search import CATALOG_ANCESTOR_MODE, CatalogAncestorSearch
from catalog_retrieval import CatalogRetrieval, TITLE_FIELDS
from component_scoped_search import COMPONENT_SCOPE_MODE, ComponentScopedSearch
from corroborated_article_search import CORROBORATED_ARTICLE_MODE, CorroboratedArticleSearch
from cross_field_catalog import CrossFieldCatalog
from declared_material_search import MATERIAL_ROLE_MODES, DeclaredMaterialSearch
from department_reserve_search import DEPARTMENT_RESERVE_MODE, DepartmentReserveSearch
from dutch_compound_search import COMPOUND_MODES, DutchCompoundSearch
from explicit_variant_search import EXPLICIT_VARIANT_MODE, ExplicitVariantSearch
from field_agreement_reserve import FIELD_AGREEMENT_MODE, FieldAgreementReserve
from family_diversity_search import FAMILY_DIVERSITY_SLOTS, FamilyDiversitySearch
from field_rank_fusion import FIELD_FUSION_MODES, FieldRankFusion
from catalog_family_retrieval import CATALOG_FAMILY_MODES, CatalogFamilyRetrieval
from catalog_identity_reserve import CATALOG_IDENTITY_MODES, CatalogIdentityReserve
from field_reserve_retrieval import FIELD_RESERVE_MODES, FieldReserveSearch, selected_fields
from label_coverage_search import LABEL_COVERAGE_MODES, LabelCoverageSearch
from legacy_article_search import MODES as LEGACY_ARTICLE_MODES, LegacyArticleSearch
from packed_article_search import PACKED_ARTICLE_MODE, PackedArticleSearch
from machine_function_search import MACHINE_FUNCTION_MODE, MachineFunctionSearch
from mortise_lock_search import MORTISE_LOCK_FIRST, MORTISE_LOCK_MODE, MORTISE_LOCK_RATED, MortiseLockSearch
from localized_role_reserve import LOCALIZED_ROLE_MODES, LocalizedRoleReserve
from multilingual_exact_search import MULTILINGUAL_EXACT_MODES, MultilingualExactSearch
from powered_catalog import PoweredCatalogSearch
from role_retrieval import PROTECTED_COUNTS, ROLE_MODES, ProtectedRoleSearch, RoleRetrieval
from tabular_article_focus import TABULAR_FOCUS_MODES, TabularArticleFocus
from technical_retrieval import TechnicalRetrieval
from weighted_article_search import WEIGHTED_ARTICLE_MODES, WeightedArticleSearch
from xml_context_search import XMLContextSearch, XML_SEARCH_MODES
from xml_article_properties import XMLArticleProperties, XML_PROPERTY_MODES
from xml_corroborated_search import XML_CORROBORATED_MODE, XMLCorroboratedSearch
from xml_french_phrase_search import FRENCH_PHRASE_MODES, FrenchPhraseSearch
from xml_group_corroboration_search import GROUP_CORROBORATION_MODES, GroupCorroborationSearch
from xml_group_variant_search import XML_GROUP_VARIANT_MODE, XMLGroupVariantSearch
from xml_intro_phrase_search import XML_INTRO_MODES, XMLIntroPhraseSearch


TITLE_MODES = {"title_only", "title_weighted", "title_reserve"}
ARTICLE_VIEW_MODES = {"description_view": "description", "named_property_view": "property"}
DESCRIPTIONS = {"description", "omschrijving", "beschreibung", "omschrijvingartikel"}
ADDITIONAL_TITLES = {"bezeichnung", "article name", "articletext"}


def primary_text(evidence):
    titles, descriptions = [], []
    for field in evidence.split(" | "):
        key, separator, value = field.partition(": ")
        if not separator:
            continue
        name = key.casefold()
        if name in TITLE_FIELDS | ADDITIONAL_TITLES:
            titles.append(value[:160])
        elif name in DESCRIPTIONS:
            descriptions.append(value[:160])
    return " ".join(list(dict.fromkeys(titles or descriptions))[:3])


class TitleRetrieval:
    def __init__(self, lexical, mode):
        if mode not in TITLE_MODES:
            raise ValueError(f"Unknown title retrieval mode: {mode}")
        self.lexical = lexical
        self.mode = mode

    def retrieve(self, evidence, limit, language):
        title = primary_text(evidence)
        if not title or limit < 2:
            return self.lexical.retrieve(evidence, limit, language)
        if self.mode == "title_only":
            return self.lexical.retrieve(title, limit, language)

        pool = max(32, limit * 3)
        baseline = self.lexical.retrieve(evidence, pool, language)
        title_ranked = self.lexical.retrieve(title, pool, language)
        if not baseline or not title_ranked:
            return (baseline or title_ranked)[:limit]
        baseline_scores = dict(baseline)
        scale = baseline[0][1] / title_ranked[0][1]
        title_scores = {path: score * scale for path, score in title_ranked}
        if self.mode == "title_weighted":
            combined = [(path, 0.45 * baseline_scores.get(path, 0) + 0.55 * title_scores.get(path, 0))
                        for path in baseline_scores.keys() | title_scores.keys()]
            return sorted(combined, key=lambda item: (-item[1], item[0]))[:limit]

        retained = baseline[:(limit + 1) // 2]
        seen = {path for path, _ in retained}
        tail = []
        for primary, full in zip_longest(title_scores, baseline_scores):
            for path in (primary, full):
                if path is None or path in seen:
                    continue
                seen.add(path)
                score = max(baseline_scores.get(path, 0), title_scores.get(path, 0))
                tail.append((path, min(score, retained[-1][1])))
                if len(retained) + len(tail) == limit:
                    return retained + tail
        return retained + tail


class ArticleViewSearch:
    def __init__(self, lexical, mode):
        self.lexical, self.view = lexical, ARTICLE_VIEW_MODES[mode]

    def retrieve(self, evidence, limit, language):
        field = selected_fields(evidence).get(self.view, "")
        return self.lexical.retrieve(field, limit, language) if field else []


def search_view(catalog, lexical, mode, role_search=None):
    if mode == EXPLICIT_VARIANT_MODE:
        return ExplicitVariantSearch(catalog, lexical)
    if mode == CORROBORATED_ARTICLE_MODE:
        return CorroboratedArticleSearch(catalog, lexical, role_search)
    if mode == PACKED_ARTICLE_MODE:
        return PackedArticleSearch(catalog, lexical)
    if mode in ARTICLE_ROLE_RESERVES:
        return ArticleRoleFusion(catalog, lexical, *ARTICLE_ROLE_RESERVES[mode])
    if mode == FIELD_AGREEMENT_MODE:
        return FieldAgreementReserve(lexical)
    if mode in ARTICLE_FIELD_MODES:
        return ArticleFieldSearch(lexical, mode)
    if mode == SEARCH_MODE:
        return ArticleSeriesSearch(lexical)
    if mode in FIELD_RESERVE_MODES:
        return FieldReserveSearch(lexical, mode)
    if mode in FAMILY_DIVERSITY_SLOTS:
        return FamilyDiversitySearch(catalog, lexical, mode)
    if mode in MULTILINGUAL_EXACT_MODES:
        return MultilingualExactSearch(catalog, lexical, mode)
    if mode in LOCALIZED_ROLE_MODES:
        return LocalizedRoleReserve(catalog, lexical, mode)
    if mode in ARTICLE_KIND_MODES:
        return ArticleKindReserve(catalog, lexical, mode)
    if mode in MATERIAL_ROLE_MODES:
        return DeclaredMaterialSearch(catalog, lexical, mode)
    if mode in FIELD_FUSION_MODES:
        return FieldRankFusion(lexical, mode)
    if mode in CATALOG_IDENTITY_MODES:
        return CatalogIdentityReserve(catalog, lexical, mode)
    if mode in CATALOG_FAMILY_MODES:
        return CatalogFamilyRetrieval(catalog, lexical, mode)
    if mode == DEPARTMENT_RESERVE_MODE:
        return DepartmentReserveSearch(catalog, lexical)
    if mode in LABEL_COVERAGE_MODES:
        return LabelCoverageSearch(catalog, lexical, mode)
    if mode in LEGACY_ARTICLE_MODES:
        return LegacyArticleSearch(lexical, mode)
    if mode in XML_SEARCH_MODES:
        return XMLContextSearch(lexical, mode)
    if mode in XML_PROPERTY_MODES:
        return XMLArticleProperties(lexical, mode)
    if mode == XML_CORROBORATED_MODE:
        return XMLCorroboratedSearch(catalog, lexical)
    if mode in FRENCH_PHRASE_MODES:
        return FrenchPhraseSearch(catalog, lexical, mode)
    if mode in GROUP_CORROBORATION_MODES:
        return GroupCorroborationSearch(lexical, mode)
    if mode in TABULAR_FOCUS_MODES:
        return TabularArticleFocus(lexical, mode)
    if mode in COMPOUND_MODES:
        return DutchCompoundSearch(catalog, lexical, mode)
    if mode == XML_GROUP_VARIANT_MODE:
        return XMLGroupVariantSearch(catalog, lexical)
    if mode in XML_INTRO_MODES:
        return XMLIntroPhraseSearch(catalog, lexical, mode)
    if mode in PROTECTED_COUNTS:
        indexed = role_search if role_search is not None else RoleRetrieval(catalog, lexical, "role_chars")
        return ProtectedRoleSearch(indexed, PROTECTED_COUNTS[mode])
    if mode in ROLE_MODES:
        if mode == "role_chars" and role_search is not None:
            return role_search
        return RoleRetrieval(catalog, lexical, mode)
    if mode in TITLE_MODES:
        return TitleRetrieval(lexical, mode)
    if mode in ARTICLE_VIEW_MODES:
        return ArticleViewSearch(lexical, mode)
    if mode == "cross_field_catalog":
        return CrossFieldCatalog(catalog, lexical)
    if mode in ALIAS_SEARCH_MODES:
        return CatalogAliasSearch(catalog, lexical, mode)
    if mode == CATALOG_ANCESTOR_MODE:
        return CatalogAncestorSearch(catalog, lexical)
    if mode == COMPONENT_SCOPE_MODE:
        return ComponentScopedSearch(catalog, lexical)
    if mode in WEIGHTED_ARTICLE_MODES:
        return WeightedArticleSearch(catalog, lexical, mode)
    if mode == MACHINE_FUNCTION_MODE:
        return MachineFunctionSearch(catalog, lexical)
    if mode in {MORTISE_LOCK_MODE, MORTISE_LOCK_FIRST, MORTISE_LOCK_RATED}:
        return MortiseLockSearch(catalog, lexical, first=mode != MORTISE_LOCK_MODE,
                                 require_rating=mode == MORTISE_LOCK_RATED)
    if mode in {"powered_catalog", "powered_catalog_aliases"}:
        return PoweredCatalogSearch(catalog, lexical, include_aliases=mode == "powered_catalog_aliases")
    if mode == "technical":
        return TechnicalRetrieval(catalog, lexical)
    return CatalogRetrieval(catalog, lexical, mode)
