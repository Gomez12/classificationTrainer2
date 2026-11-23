"""Apply the guarded paired decision after the original category pipeline."""

from time import perf_counter

from .machine_function_search import MachineFunctionSearch
from .position_balanced import answer_prefix_scorer, pair_choice
from .role_expansion_search import ROLE_REPLACEMENT_MODE, RoleExpansionSearch
from .semantic import messages


def leaf_of(result):
    detail = result["Classification"][0]["EzBaseClassification"]
    return "/".join(detail[f"Classification{level}Id"] for level in range(1, 5)) if detail else None


class RoleComparison:
    def __init__(self, classifier):
        self.classifier = classifier
        self.instructions = (classifier.bundle / "instructions/compare-two-options.md").read_text(encoding="utf-8")
        lexical = classifier.search
        rank = RoleExpansionSearch(classifier.catalog, lexical, ROLE_REPLACEMENT_MODE)
        self.search = rank.attach(MachineFunctionSearch(classifier.catalog, lexical))
        self.scorer = answer_prefix_scorer(classifier.model, "Selected option:")

    def choose(self, product, requested, original, primary, started):
        current = original["Classification"][0]["Status"]
        if current not in {"classified", "needs_review"} or primary["model_seconds"] is None:
            return original, primary
        alternative, info = self.classifier._classify(product, requested, self.search)
        use_alternative = False
        extra_seconds = 0.0
        margin = None
        proposed = leaf_of(alternative)
        output = leaf_of(original)
        if proposed and proposed != output and info["model_seconds"] is not None:
            rival = output or next((leaf for leaf in primary["candidates"] if leaf != proposed), None)
            if rival:
                first, first_seconds = self.scorer(messages(self.instructions, product.evidence,
                    self.classifier.catalog, (rival, proposed)), 2)
                reverse, second_seconds = self.scorer(messages(self.instructions, product.evidence,
                    self.classifier.catalog, (proposed, rival)), 2)
                extra_seconds = first_seconds + second_seconds
                use_alternative, margin = pair_choice(first, reverse, self.classifier.config["minimum_model_margin"])
        total = primary["model_seconds"] + (info["model_seconds"] or 0) + extra_seconds
        selected = info if use_alternative else primary
        diagnostics = {**selected, "seconds": perf_counter() - started, "model_seconds": total,
                       "role_comparison": {"attempted": margin is not None, "accepted": use_alternative,
                                           "score_gap": margin, "pair_model_seconds": extra_seconds}}
        return (alternative if use_alternative else original), diagnostics
