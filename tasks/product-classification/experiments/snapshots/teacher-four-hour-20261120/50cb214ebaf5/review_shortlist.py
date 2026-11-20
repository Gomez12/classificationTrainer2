"""Probe one independent candidate shortlist after semantic abstention."""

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
        engine.series_search = AlternateCandidates(original_search, shortlist)
        try:
            retry, diagnostics = engine.classify(product, entry["RequestedDescriptionLanguage"])
        finally:
            engine.series_search = original_search

        status, leaf = predicted(retry)
        accepted = status == "classified" and leaf in new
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
