"""Train support and rejection on the same normalized product."""

from collections import defaultdict, deque


def schedule(rows, rng, control_every):
    articles = defaultdict(list)
    for row in rows:
        articles[row["evidence_key"]].append(row)
    products, controls = defaultdict(list), defaultdict(list)
    for records in articles.values():
        true, false = [r for r in records if r["supported"]], [r for r in records if not r["supported"]]
        first = records[0]
        if not all((row["group"], row["expected"], row["model_evidence"])
                   == (first["group"], first["expected"], first["model_evidence"]) for row in records):
            raise ValueError("An entailment pair changed its normalized product")
        if first["expected"] and len(true) == len(false) == 1:
            products[first["group"]].append((true[0], false[0]))
        elif not first["expected"] and not true:
            controls[first["group"]].extend((row,) for row in false)
        else:
            raise ValueError("Expected one matched support/rejection pair per classifiable training article")
    if not products or not controls:
        raise ValueError("Matched entailment requires positive pairs and insufficient evidence controls")

    def spread(groups):
        ordered = list(groups)
        rng.shuffle(ordered)
        queues = []
        for group in ordered:
            choices = groups[group]
            rng.shuffle(choices)
            queues.append(deque(choices))
        result = []
        while queues:
            result.extend(queue.popleft() for queue in queues)
            queues = [queue for queue in queues if queue]
        return result

    pairs = spread(products)
    controls = spread(controls)

    def nth(step):
        reviews, remainder = divmod(step, control_every)
        if not remainder:
            return controls[(reviews - 1) % len(controls)]
        return pairs[(step - reviews - 1) % len(pairs)]

    return nth


def contrast_loss(torch, unit, score, gap, weight):
    logits = torch.stack([score(row)[0] for row in unit])
    labels = torch.tensor([0 if row["supported"] else 1 for row in unit], device=logits.device)
    loss = torch.nn.functional.cross_entropy(logits, labels)
    if len(unit) == 1:
        return loss, None
    advantages = logits[:, 0] - logits[:, 1]
    separation = advantages[0] - advantages[1]
    loss = loss + weight * torch.relu(gap - separation)
    return loss, float(separation.detach())
