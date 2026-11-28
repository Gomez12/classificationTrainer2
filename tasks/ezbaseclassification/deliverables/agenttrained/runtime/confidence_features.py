"""Evidence available when scoring an issued level-4 classification."""

from math import exp, log

from .confidence_context import CONTEXT_FEATURES
from .confidence_inline import INLINE_FEATURES


BASE_FEATURES = (
    "choice_log_odds",
    "rejection_gap",
    "choice_gap",
    "winning_logit",
    "first_choice",
    "title_match",
    "title_advantage",
    "evidence_match",
    "evidence_advantage",
    "related_options",
)
FEATURES = BASE_FEATURES + CONTEXT_FEATURES + INLINE_FEATURES


def log_odds(scores, winner):
    remaining = [score for letter, score in scores.items() if letter != winner]
    maximum = max(remaining)
    total = sum(exp(score - maximum) for score in remaining)
    return scores[winner] - maximum - log(total)


def label_support(label, evidence):
    if not label or not evidence:
        return 0.0
    return len(label.intersection(evidence)) / len(label)


def features(evidence, menu, scores, winner, catalog, terms, product_fields, context=None):
    """Return features in a stable order for the calibrated probability model."""
    names, descriptions, traits = product_fields(evidence)
    title_terms = set(terms(names))
    evidence_terms = set(terms(" ".join((names, descriptions, traits))))
    title_support, evidence_support = [], []
    for leaf in menu:
        labels = [set(terms(label)) for label in catalog.nodes[leaf].values()]
        title_support.append(max((label_support(label, title_terms) for label in labels), default=0.0))
        evidence_support.append(max((label_support(label, evidence_terms) for label in labels), default=0.0))
    position = ord(winner) - ord("A")
    leaf = menu[position]
    other_choices = [score for letter, score in scores.items() if letter not in (winner, "X")]
    runner_up = max(other_choices, default=scores["X"])
    other_titles = [value for index, value in enumerate(title_support) if index != position]
    other_evidence = [value for index, value in enumerate(evidence_support) if index != position]
    family = leaf.rpartition("/")[0]
    base = (
        log_odds(scores, winner),
        scores[winner] - scores["X"],
        scores[winner] - runner_up,
        scores[winner],
        float(position == 0),
        title_support[position],
        title_support[position] - max(other_titles, default=0.0),
        evidence_support[position],
        evidence_support[position] - max(other_evidence, default=0.0),
        sum(option != leaf and option.rpartition("/")[0] == family for option in menu),
    )
    return base if context is None else base + context.measure(evidence, leaf)
