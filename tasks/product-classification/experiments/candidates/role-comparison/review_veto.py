"""Let the fitted comparator withdraw unsupported outputs from the sealed base policy."""

from time import perf_counter

from .learned_review import LearnedReviewRuntime
from .position_balanced import aligned_scores, pair_choice
from .role_comparison import RoleComparison, leaf_of
from .semantic import messages


class ReviewVetoComparison(RoleComparison):
    """Use the fitted model only on issued results after the unadapted comparison."""

    def choose(self, product, requested, original, primary, started):
        current = original["Classification"][0]["Status"]
        if current not in {"classified", "needs_review"} or primary["model_seconds"] is None:
            return original, primary
        engine = self.classifier
        minimum = engine.config["minimum_model_margin"]
        picked, selected = original, primary
        comparisons = {"attempted": False, "accepted": False, "explicit_review": False, "pair_model_seconds": 0.0}
        pair = None
        with engine.model.model.disable_adapter():
            alternative, info = engine._classify(product, requested, self.search)
            proposed, existing = leaf_of(alternative), leaf_of(original)
            if proposed and proposed != existing and info["model_seconds"] is not None:
                rival = existing or next((leaf for leaf in primary["candidates"] if leaf != proposed), None)
                if rival:
                    options = (rival, proposed)
                    pair = tuple(messages(self.instructions, product.evidence, engine.catalog, choices)
                                 for choices in (options, options[::-1]))
                    first, first_time = self.scorer(pair[0], 2)
                    reverse, reverse_time = self.scorer(pair[1], 2)
                    accepted, margin = pair_choice(first, reverse, minimum)
                    comparisons.update(attempted=True, accepted=accepted, score_gap=margin,
                                       pair_model_seconds=first_time + reverse_time)
                    if accepted:
                        picked, selected = alternative, info
        if pair and leaf_of(picked):
            try:
                (first, first_time), (reverse, reverse_time) = (self.scorer(prompt, 2) for prompt in pair)
            except (ValueError, RuntimeError):
                return picked, {**selected, "seconds": perf_counter() - started,
                                "model_seconds": primary["model_seconds"] + (info["model_seconds"] or 0)
                                + comparisons["pair_model_seconds"],
                                "role_comparison": {**comparisons, "unavailable": True}}
            original_score, alternate_score, review_score = aligned_scores(first, reverse)
            gap = review_score - max(original_score, alternate_score)
            comparisons["review_margin"] = gap
            comparisons["veto_checked"] = True
            comparisons["pair_model_seconds"] += first_time + reverse_time
            if gap >= minimum:
                picked = engine.finish(product, "needs_review", "no_supported_candidate", requested=requested)
                comparisons.update(explicit_review=True, accepted=False)
        model_seconds = primary["model_seconds"] + (info["model_seconds"] or 0) + comparisons["pair_model_seconds"]
        return picked, {**selected, "seconds": perf_counter() - started, "model_seconds": model_seconds,
                        "role_comparison": comparisons}


class ReviewVetoRuntime(LearnedReviewRuntime):
    def __init__(self, classifier):
        self.classifier = classifier
        self.comparison = ReviewVetoComparison(classifier)
