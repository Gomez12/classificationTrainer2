"""Evaluate the sealed comparison with a local, guarded product-prefix cache."""

from time import perf_counter

from .machine_function_search import MachineFunctionSearch
from .position_balanced import answer_prefix_scorer, pair_choice
from .role_expansion_search import ROLE_REPLACEMENT_MODE, RoleExpansionSearch
from .semantic import messages
from .shared_choice_prefill import shared_choice_scores


ANSWER_PREFIX = "Selected option:"
PRECISION_GUARD = 0.125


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
        self.scorer = answer_prefix_scorer(classifier.model, ANSWER_PREFIX)
        self.choice_tokens = {
            letter: classifier.model.tokenizer.encode(f" {letter}", add_special_tokens=False) for letter in "ABX"
        }

    def compare(self, first, reverse):
        start = perf_counter()
        model = self.classifier.model
        minimum = self.classifier.config["minimum_model_margin"]
        route = "plain"
        if model.device == "mps":
            try:
                encoded = [model.tokenizer.apply_chat_template(
                    [*conversation, {"role": "assistant", "content": ANSWER_PREFIX}],
                    tokenize=True, continue_final_message=True, enable_thinking=False,
                    return_dict=True, return_tensors="pt",
                ).to(model.device) for conversation in (first, reverse)]
                scores, _, shared = shared_choice_scores(model, *encoded, self.choice_tokens)
                accepted, margin = pair_choice(*scores, minimum)
                if abs(margin - minimum) > PRECISION_GUARD:
                    return accepted, margin, perf_counter() - start, {"route": "shared", "tokens": shared}
                route = "precision_fallback"
            except (AttributeError, RuntimeError, TypeError, ValueError):
                route = "cache_unavailable"
        original, _ = self.scorer(first, 2)
        swapped, _ = self.scorer(reverse, 2)
        accepted, margin = pair_choice(original, swapped, minimum)
        return accepted, margin, perf_counter() - start, {"route": route}

    def choose(self, product, requested, original, primary, started):
        current = original["Classification"][0]["Status"]
        if current not in {"classified", "needs_review"} or primary["model_seconds"] is None:
            return original, primary
        alternative, info = self.classifier._classify(product, requested, self.search)
        use_alternative = False
        extra_seconds = 0.0
        margin = None
        cache = None
        proposed = leaf_of(alternative)
        output = leaf_of(original)
        if proposed and proposed != output and info["model_seconds"] is not None:
            rival = output or next((leaf for leaf in primary["candidates"] if leaf != proposed), None)
            if rival:
                catalog = self.classifier.catalog
                first = messages(self.instructions, product.evidence, catalog, (rival, proposed))
                reverse = messages(self.instructions, product.evidence, catalog, (proposed, rival))
                use_alternative, margin, extra_seconds, cache = self.compare(first, reverse)
        total = primary["model_seconds"] + (info["model_seconds"] or 0) + extra_seconds
        selected = info if use_alternative else primary
        diagnostics = {**selected, "seconds": perf_counter() - started, "model_seconds": total,
                       "role_comparison": {"attempted": margin is not None, "accepted": use_alternative,
                                           "score_gap": margin, "pair_model_seconds": extra_seconds}}
        if cache:
            diagnostics["role_comparison"]["prefill"] = cache
        return (alternative if use_alternative else original), diagnostics
