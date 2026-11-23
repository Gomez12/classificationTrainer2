"""Use the fitted comparator only for the final two-category decision."""

from time import perf_counter

from .position_balanced import aligned_scores
from .role_comparison import RoleComparison, leaf_of
from .semantic import messages


class LearnedReviewComparison(RoleComparison):
    """Keep both input routes on the same unadapted model."""

    def choose(self, product, requested, original, primary, started):
        current = original["Classification"][0]["Status"]
        if current not in {"classified", "needs_review"} or primary["model_seconds"] is None:
            return original, primary
        engine = self.classifier
        with engine.model.model.disable_adapter():
            alternative, info = engine._classify(product, requested, self.search)
        proposed, original_leaf = leaf_of(alternative), leaf_of(original)
        picked, metrics = original, primary
        compare = {"attempted": False, "accepted": False, "explicit_review": False, "pair_model_seconds": 0.0}
        if proposed and proposed != original_leaf and info["model_seconds"] is not None:
            rival = original_leaf or next((leaf for leaf in primary["candidates"] if leaf != proposed), None)
            if rival:
                pairs = (rival, proposed)
                first, first_time = self.scorer(messages(self.instructions, product.evidence, engine.catalog, pairs), 2)
                reverse, second_time = self.scorer(messages(self.instructions, product.evidence, engine.catalog, pairs[::-1]), 2)
                baseline, replacement, review = aligned_scores(first, reverse)
                minimum = engine.config["minimum_model_margin"]
                review_gap = review - max(baseline, replacement)
                replacement_gap = replacement - max(baseline, review)
                compare.update(attempted=True, pair_model_seconds=first_time + second_time,
                               score_gap=replacement_gap, review_margin=review_gap)
                if replacement_gap >= minimum:
                    picked, metrics = alternative, info
                    compare["accepted"] = True
                elif original_leaf and review_gap >= minimum:
                    picked = engine.finish(product, "needs_review", "no_supported_candidate", requested=requested)
                    compare["explicit_review"] = True
        model_seconds = primary["model_seconds"] + (info["model_seconds"] or 0) + compare["pair_model_seconds"]
        return picked, {**metrics, "seconds": perf_counter() - started,
                        "model_seconds": model_seconds, "role_comparison": compare}


class LearnedReviewRuntime:
    """Run a base-model classifier and the trained final comparator through one local model."""

    def __init__(self, classifier):
        self.classifier = classifier
        self.comparison = LearnedReviewComparison(classifier)

    def classify(self, product, requested="nl-NL"):
        started = perf_counter()
        with self.classifier.model.model.disable_adapter():
            result, diagnostics = self.classifier._classify(product, requested)
        if diagnostics["model_seconds"] is None:
            return result, diagnostics
        try:
            return self.comparison.choose(product, requested, result, diagnostics, started)
        except (ValueError, RuntimeError):
            return result, {**diagnostics, "seconds": perf_counter() - started,
                            "role_comparison": {"unavailable": True}}
