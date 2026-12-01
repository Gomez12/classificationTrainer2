"""Supervise and measure genuinely ambiguous 200-path review suggestions."""

from collections import Counter


def offer_review_alternatives(paths, alternatives):
    offered = set(paths)
    missing = [path for path in alternatives if path not in offered]
    if not missing:
        return paths
    protected = set(alternatives)
    tail = [index for index in reversed(range(len(paths))) if paths[index] not in protected]
    removed = set(tail[:len(missing)])
    return [path for index, path in enumerate(paths) if index not in removed] + missing


def review_suggestions_loss(torch, options, possible, margin):
    supported = set(possible)
    other = [index for index in range(1, len(options)) if index not in supported]
    last_supported = options[list(possible)].amin()
    outside_ten = options[other].topk(11 - len(possible)).values[-1]
    rank_loss = torch.nn.functional.softplus(outside_ten - last_supported + margin)
    scores = torch.nn.functional.log_softmax(options[1:], dim=-1)
    list_loss = -scores[[index - 1 for index in possible]].mean()
    return 0.6 * list_loss + 0.4 * rank_loss


def suggestion_metrics(rows, label):
    scores = Counter()
    for row in rows:
        possible = set(row.get("possible_leaves", ()))
        if row["expected"] or len(possible) != 2:
            continue
        outcome = row["arms"][label]
        ten = set(outcome["ranked"][:10])
        both = possible <= ten
        review = outcome["prediction"] is None
        scores.update(controls=1, both_offered=int(possible <= set(row["paths"])),
                      at_least_one_in_top_ten=int(bool(possible & ten)), both_in_top_ten=int(both),
                      both_in_top_three=int(possible <= set(outcome["ranked"][:3])),
                      appropriate_review=int(review), review_with_both_suggestions=int(review and both))
    return scores
