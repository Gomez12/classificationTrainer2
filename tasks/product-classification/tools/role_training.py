"""Supervise choice sensitivity to opposite article roles with a shared shortlist."""

from collections import defaultdict
from random import Random


def role_schedule(rows, catalog, width, seed):
    baseline = []
    groups = defaultdict(list)
    for row in rows:
        if role := row.get("role_contrast"):
            groups[row["group"]].append(row)
        if not role or role["in_base"]:
            baseline.append(row)
    result = []
    for examples in groups.values():
        ordered = sorted(examples, key=lambda row: (row["expected"] is None, row["evidence_case"]))
        positive = ordered[:2]
        options = positive[0]["role_contrast"]["options"]
        expected = {row["expected"] for row in positive}
        if (len(ordered) not in {2, 3} or len(expected) != 2 or None in expected
                or {row["evidence_case"] for row in positive} != {"description_role", "title_role"}
                or len(set(options)) != width or len(options) != width or not expected <= set(options)
                or any(path.count("/") != 3 or path not in catalog.nodes for path in options)
                or any(row["role_contrast"]["options"] != options for row in ordered)
                or len(ordered) == 3 and ordered[-1]["expected"] is not None):
            raise ValueError("A supervised role group needs two distinct supported labels and a common option list")
        result.append(ordered)
    if not baseline or not result:
        raise ValueError("A role curriculum needs both baseline records and reviewed role groups")
    Random(seed).shuffle(result)
    return baseline, result


def role_loss(torch, rows, products, classifier, formatter, choose, letters, config, seed):
    options = rows[0]["role_contrast"]["options"].copy()
    Random(seed).shuffle(options)
    model = classifier.model
    tokens = [model.tokens[letter] for letter in letters[:len(options)] + letters[-1]]
    targets = [options.index(row["expected"]) if row["expected"] else len(options) for row in rows]
    scores = []
    for row in rows:
        product = products[row["id"]]
        prompt = formatter(classifier.instructions, product.evidence, classifier.catalog, options)
        scores.append(choose(prompt, tokens))
    weights = torch.cat(scores)
    loss = torch.nn.functional.cross_entropy(weights, torch.tensor(targets, device=weights.device))
    left, right = targets[:2]
    margins = torch.stack((weights[0, left] - weights[0, right],
                           weights[1, right] - weights[1, left]))
    loss = loss + config["weight"] * torch.relu(config["gap"] - margins).mean()
    return loss, [float(value) for value in margins.detach()]
