"""Probe one independent candidate shortlist after semantic abstention."""

from string import ascii_uppercase
from time import perf_counter

from role_retrieval import RoleRetrieval
from title_trial import predicted


SEMANTIC_REVIEW_REASONS = {"ambiguous_product", "no_supported_candidate"}


class AlternateCandidates:
    def __init__(self, original_search, options):
        self.baseline = original_search.baseline
        self.options = options

    def retrieve_product(self, product, limit):
        return self.options[:limit]


def repeated_choice(engine, product, outcome, original, shortlist, allowed, started):
    original_search = engine.series_search
    requested = outcome["Classification"][0]["RequestedDescriptionLanguage"]
    engine.series_search = AlternateCandidates(original_search, shortlist)
    try:
        retry, diagnostics = engine.classify(product, requested)
    finally:
        engine.series_search = original_search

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
