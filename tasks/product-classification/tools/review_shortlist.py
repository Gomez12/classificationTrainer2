"""Probe one independent candidate shortlist after semantic abstention."""

from copy import copy
from string import ascii_uppercase
from time import perf_counter

from article_kind_reserve import ArticleKindReserve
from corroborated_article_search import CorroboratedArticleSearch
from corroborated_article_role import CorroboratedArticleRole
from article_material_guard import ArticleMaterialGuard
from declared_interface_guard import DeclaredInterfaceGuard
from explicit_variant_search import ExplicitVariant
from field_reserve_retrieval import selected_fields
from machine_function_search import MachineFunctionSearch
from role_retrieval import RoleRetrieval, words
from title_trial import predicted


SEMANTIC_REVIEW_REASONS = {"ambiguous_product", "no_supported_candidate"}


class AlternateCandidates:
    def __init__(self, original_search, options):
        self.baseline = original_search.baseline
        self.options = options

    def retrieve_product(self, product, limit):
        return self.options[:limit]


def repeated_choice(engine, product, outcome, original, shortlist, allowed, started, *, expanded_limit=None):
    original_search, original_config = engine.series_search, engine.config
    requested = outcome["Classification"][0]["RequestedDescriptionLanguage"]
    if expanded_limit is not None:
        # Keep the sealed search type and its query and recovery behavior.
        expanded = copy(original_search)
        expanded.retrieve_product = lambda _product, limit: shortlist[:limit]
        engine.series_search = expanded
        engine.config = {**original_config, "hybrid_limit": expanded_limit}
    else:
        engine.series_search = AlternateCandidates(original_search, shortlist)
    try:
        retry, diagnostics = engine.classify(product, requested)
    finally:
        engine.series_search, engine.config = original_search, original_config

    status, leaf = predicted(retry)
    accepted = status == "classified" and leaf in allowed
    calls = [info["model_seconds"] for info in (original, diagnostics) if info["model_seconds"] is not None]
    return (retry if accepted else outcome), {
        **(diagnostics if accepted else original),
        "seconds": original["seconds"] + perf_counter() - started,
        "model_seconds": sum(calls) if calls else None,
        "review_rescue": "accepted" if accepted else "declined",
        "second_stage": {"status": status, "prediction": leaf, "margin": diagnostics["margin"],
                         "model_called": diagnostics["model_seconds"] is not None,
                         "candidates": diagnostics["candidates"]},
    }


class ReviewShortlist:
    def __init__(self, classifier):
        self.classifier = classifier
        self.search = RoleRetrieval(classifier.catalog, classifier.search, "role_chars_fused")

    def retry(self, product, outcome, original):
        started = perf_counter()
        entry = outcome["Classification"][0]
        if (entry["Status"] != "needs_review" or not original["candidates"]
                or not entry["Reason"] or entry["Reason"]["Code"] not in SEMANTIC_REVIEW_REASONS):
            return outcome, {**original, "review_rescue": "not_attempted"}

        engine = self.classifier
        original_search = engine.series_search
        limit = engine.config["hybrid_limit"]
        baseline = original_search.retrieve_product(product, limit)
        previous = set(original["candidates"])
        ranked = self.search.retrieve(product.evidence, 24, product.language)
        new = [leaf for leaf, _ in ranked if leaf not in previous][:limit // 2]
        if len(baseline) != limit or not new:
            return outcome, {**original, "review_rescue": "no_distinct_options"}

        paths = [leaf for leaf, _ in baseline]
        for index, candidate in enumerate(new):
            paths.insert(index * 2 + 1, candidate)
        shortlist = [(path, score) for path, (_, score) in zip(paths, baseline)]
        return repeated_choice(engine, product, outcome, original, shortlist, set(new), started)


class AmbiguousReviewPair:
    """Recheck the leading choice against a single original competing option."""

    def __init__(self, classifier):
        self.classifier = classifier

    def retry(self, product, outcome, original):
        started = perf_counter()
        entry = outcome["Classification"][0]
        options = original["candidates"]
        choice = original.get("model_choice")
        if (entry["Status"] != "needs_review" or entry["Reason"] != {"Code": "ambiguous_product"}
                or len(options) < 2 or not choice or len(choice) != 1 or choice not in ascii_uppercase[:len(options)]):
            return outcome, {**original, "review_rescue": "not_attempted"}
        engine = self.classifier
        ranked = engine.series_search.retrieve_product(product, len(options))
        if [path for path, _ in ranked] != options:
            raise ValueError("The focused comparison changed the original candidates")
        leading = ascii_uppercase.index(choice)
        competitor = 1 if leading == 0 else 0
        shortlist = [ranked[index] for index in sorted((leading, competitor))]
        return repeated_choice(engine, product, outcome, original, shortlist, {options[leading]}, started)


class CorroboratedReviewPair:
    """Compare one corroborated new path against the prior leading choice."""

    def __init__(self, classifier):
        self.classifier = classifier
        self.search = CorroboratedArticleSearch(classifier.catalog, classifier.search)

    def retry(self, product, outcome, original):
        started = perf_counter()
        entry, = outcome["Classification"]
        paths = original["candidates"]
        if (entry["Status"] != "needs_review" or original["model_seconds"] is None or len(paths) != 8
                or (entry["Reason"] or {}).get("Code") not in SEMANTIC_REVIEW_REASONS):
            return outcome, {**original, "review_rescue": "not_attempted"}
        engine = self.classifier
        ranked = engine.series_search.retrieve_product(product, 8)
        alternate = self.search.retrieve_product(product, 8)
        if [path for path, _ in ranked] != paths or len(alternate) != 8 or alternate[-1][0] in paths:
            return outcome, {**original, "review_rescue": "no_distinct_options"}
        choice = original.get("model_choice")
        leading = ascii_uppercase.index(choice) if choice and choice in ascii_uppercase[:8] else 0
        new = alternate[-1][0]
        score = ranked[0][1]
        return repeated_choice(engine, product, outcome, original, [(paths[leading], score), (new, score)],
                               {new}, started, expanded_limit=2)


class ExplicitVariantReview:
    """Use independently typed evidence at the original semantic review boundary."""

    def __init__(self, classifier):
        self.classifier = classifier
        self.variants = ExplicitVariant(classifier.catalog)

    def retry(self, product, outcome, original):
        started = perf_counter()
        entry, = outcome["Classification"]
        paths = original["candidates"]
        if (entry["Status"] != "needs_review" or original["model_seconds"] is None or len(paths) != 8
                or (entry["Reason"] or {}).get("Code") not in SEMANTIC_REVIEW_REASONS):
            return outcome, {**original, "review_rescue": "not_attempted"}
        leaf = self.variants.choose(product)
        if not leaf or leaf in paths[1:]:
            return outcome, {**original, "review_rescue": "not_top_supported_variant"}
        engine = self.classifier
        if leaf not in paths:
            ranked = engine.series_search.retrieve_product(product, len(paths))
            if [path for path, _ in ranked] != paths or engine.series_search.query(product):
                return outcome, {**original, "review_rescue": "no_independent_semantic_route"}
            shortlist = [(leaf, ranked[0][1]), *ranked[:-1]]
            return repeated_choice(engine, product, outcome, original, shortlist, {leaf}, started,
                                   expanded_limit=len(paths))
        requested = entry["RequestedDescriptionLanguage"]
        language = engine.catalog.language(requested, leaf)
        if language is None:
            return outcome, {**original, "review_rescue": "description_unavailable"}
        chosen = engine.finish(product, "classified", detail=engine.catalog.result(leaf, language),
                               requested=requested)
        return chosen, {**original, "seconds": original["seconds"] + perf_counter() - started,
                        "review_rescue": "explicit_offered_variant",
                        "second_stage": {"model_called": False, "candidates": paths,
                                         "status": "classified", "prediction": leaf}}


class IndependentFieldChoice:
    """Measure release-ineligible recovery from agreement on the ranked leaf."""

    MINIMUM_SEPARATION = 0.08

    def __init__(self, classifier):
        self.classifier = classifier

    def retry(self, product, outcome, original):
        started = perf_counter()
        entry, = outcome["Classification"]
        paths = original["candidates"]
        if (entry["Status"] != "needs_review" or original["model_seconds"] is None or len(paths) < 2
                or (entry["Reason"] or {}).get("Code") not in SEMANTIC_REVIEW_REASONS):
            return outcome, {**original, "review_rescue": "not_attempted"}
        fields = selected_fields(product.evidence)
        title, description = fields.get("title", ""), fields.get("description", "")
        title_terms, description_terms = set(words(title)), set(words(description))
        if (min(len(title_terms), len(description_terms)) < 2
                or not title_terms - description_terms or not description_terms - title_terms):
            return outcome, {**original, "review_rescue": "no_independent_fields"}
        engine = self.classifier
        lead = paths[0]
        for text in (title, description):
            ranked = engine.search.retrieve(text, 2, product.language)
            if len(ranked) != 2 or ranked[0][0] != lead:
                return outcome, {**original, "review_rescue": "field_choices_disagree"}
            first, next_best = ranked[0][1], ranked[1][1]
            if first <= 0 or first - next_best < self.MINIMUM_SEPARATION * first:
                return outcome, {**original, "review_rescue": "field_rank_too_close"}
        requested = entry["RequestedDescriptionLanguage"]
        language = engine.catalog.language(requested, lead)
        if language is None:
            return outcome, {**original, "review_rescue": "description_unavailable"}
        chosen = engine.finish(product, "classified", detail=engine.catalog.result(lead, language),
                               requested=requested)
        return chosen, {**original, "seconds": original["seconds"] + perf_counter() - started,
                        "review_rescue": "field_agreement_accepted",
                        "second_stage": {"model_called": False, "candidates": paths,
                                         "status": "classified", "prediction": lead}}


class OfferedMaterialChoice:
    guard_type = ArticleMaterialGuard
    recovery_reason = "material_variant_corrected"

    def __init__(self, classifier):
        self.classifier = classifier
        self.guard = self.guard_type(classifier.catalog)

    def retry(self, product, outcome, original):
        started = perf_counter()
        status, leaf = predicted(outcome)
        paths = original["candidates"]
        if status != "classified":
            return outcome, {**original, "review_rescue": "not_attempted"}
        _, _, candidate = self.guard.compare(product.evidence, leaf, paths)
        if not candidate:
            return outcome, {**original, "review_rescue": "no_supported_material_change"}
        entry, = outcome["Classification"]
        requested = entry["RequestedDescriptionLanguage"]
        engine = self.classifier
        language = engine.catalog.language(requested, candidate)
        if language is None:
            return outcome, {**original, "review_rescue": "description_unavailable"}
        result = engine.finish(product, "classified", detail=engine.catalog.result(candidate, language),
                               requested=requested)
        return result, {**original, "seconds": original["seconds"] + perf_counter() - started,
                        "review_rescue": self.recovery_reason,
                        "second_stage": {"model_called": False, "candidates": paths,
                                         "status": "classified", "prediction": candidate}}


class OfferedInterfaceChoice(OfferedMaterialChoice):
    guard_type = DeclaredInterfaceGuard
    recovery_reason = "interface_variant_corrected"


class OfferedMachineFunction:
    """Resolve a fully evidenced offered tool only after the model abstains."""

    def __init__(self, classifier):
        self.classifier = classifier
        self.search = MachineFunctionSearch(classifier.catalog, classifier.search)

    def retry(self, product, outcome, original):
        started = perf_counter()
        entry, = outcome["Classification"]
        if (entry["Status"] != "needs_review" or original["model_seconds"] is None
                or (entry["Reason"] or {}).get("Code") not in SEMANTIC_REVIEW_REASONS):
            return outcome, {**original, "review_rescue": "not_attempted"}
        leaf = self.search.supported_leaf(product)
        if not leaf or leaf not in original["candidates"]:
            return outcome, {**original, "review_rescue": "no_offered_supported_tool"}
        requested = entry["RequestedDescriptionLanguage"]
        engine = self.classifier
        language = engine.catalog.language(requested, leaf)
        if language is None:
            return outcome, {**original, "review_rescue": "description_unavailable"}
        chosen = engine.finish(product, "classified", detail=engine.catalog.result(leaf, language),
                               requested=requested)
        return chosen, {**original, "seconds": original["seconds"] + perf_counter() - started,
                        "review_rescue": "accepted",
                        "second_stage": {"model_called": False, "candidates": original["candidates"],
                                         "status": "classified", "prediction": leaf}}


class ArticleKindReview:
    """Offer one corroborated role only after the original semantic abstention."""

    def __init__(self, classifier, mode="article_kind_extra"):
        self.classifier = classifier
        self.search = ArticleKindReserve(classifier.catalog, classifier.search, mode)

    def retry(self, product, outcome, original):
        started = perf_counter()
        entry, = outcome["Classification"]
        paths = original["candidates"]
        if (entry["Status"] != "needs_review" or original["model_seconds"] is None or len(paths) != 8
                or (entry["Reason"] or {}).get("Code") not in SEMANTIC_REVIEW_REASONS):
            return outcome, {**original, "review_rescue": "not_attempted"}
        shortlist = self.search.retrieve_product(product, 9)
        if len(shortlist) != 9:
            return outcome, {**original, "review_rescue": "no_distinct_options"}
        if [leaf for leaf, _ in shortlist[:-1]] != paths:
            raise ValueError("The proposed extra option changed the original shortlist")
        allowed, _ = shortlist[-1]
        return repeated_choice(self.classifier, product, outcome, original, shortlist, {allowed}, started,
                               expanded_limit=9)


class OfferedCorroboratedRole:
    """Recycle the tested abstention-only recovery with different article evidence."""

    def __init__(self, classifier):
        self.classifier = classifier
        self.search = CorroboratedArticleRole(classifier.catalog)

    def retry(self, product, outcome, original):
        started = perf_counter()
        entry, = outcome["Classification"]
        if (entry["Status"] != "needs_review" or original["model_seconds"] is None
                or (entry["Reason"] or {}).get("Code") not in SEMANTIC_REVIEW_REASONS):
            return outcome, {**original, "review_rescue": "not_attempted"}
        leaf = self.search.choose(product)
        if leaf is None:
            return outcome, {**original, "review_rescue": "no_independently_supported_role"}
        engine = self.classifier
        requested = entry["RequestedDescriptionLanguage"]
        language = engine.catalog.language(requested, leaf)
        if language is None:
            return outcome, {**original, "review_rescue": "description_unavailable"}
        result = engine.finish(product, "classified", detail=engine.catalog.result(leaf, language), requested=requested)
        return result, {**original, "seconds": original["seconds"] + perf_counter() - started,
                        "review_rescue": "corroborated_role_accepted",
                        "second_stage": {"model_called": False, "candidates": [*original["candidates"], leaf],
                                         "status": "classified", "prediction": leaf}}
