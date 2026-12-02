"""Estimate the ETIM family of the sold item from grouped class evidence."""

from collections import Counter, defaultdict
from math import log1p

import torch

from runtime.decisions import CLASS_CHOICES, label, safe_evidence
from runtime.infer import score_decisions


def group_candidates(catalog, menu):
    weights = Counter()
    members = defaultdict(list)
    for index, code in enumerate(menu):
        category = catalog["Class"][code]["group"]
        if category not in catalog["Group"]:
            continue
        weights[category] += 1 / (5 + index)
        members[category].append(code)
    return [key for key, _ in weights.most_common()], members


def family_prompt(catalog, release, evidence, groups, examples, locale):
    choices = []
    for code, group in zip(CLASS_CHOICES, groups, strict=False):
        names = [label(catalog["Class"][item], locale) for item in examples[group][:2]]
        description = label(catalog["Group"][group], locale)
        if names:
            description += " (" + "; ".join(names) + ")"
        choices.append(f"{code}: {description}")
    return (f"Identify the ETIM {release} product family for the item actually supplied. A family can cover many "
            "individual product types, including differently powered versions. Pick the family that includes "
            "the actual item. Choose X when none of the families fits. Answer with only the option code.\n"
            f"Product: {safe_evidence(evidence)}\n" + "\n".join(choices))


def family_scores(model, catalogs, rows, width=16):
    lookup, prompts, owner = [], [], []
    for index, row in enumerate(rows):
        version = row["version"]
        catalog = catalogs[version]
        groups, examples = group_candidates(catalog, row["menus"]["wide"])
        lookup.append({key: rank for rank, key in enumerate(groups)})
        if not groups:
            continue
        chunks = (len(groups) + width - 1) // width
        for chunk in range(chunks):
            options = groups[chunk::chunks]
            prompts.append((family_prompt(catalog, version, row["evidence"], options, examples, row["locale"]),
                            len(options)))
            owner.append((index, options))
    scores = torch.cat(list(score_decisions(model, prompts, batch_size=8))).cpu() if prompts else []
    estimates = [dict() for _ in rows]
    for (index, options), raw in zip(owner, scores, strict=True):
        for key, score in zip(options, (raw[:len(options)] - raw[-1]).tolist(), strict=True):
            estimates[index][key] = score - 0.30 * log1p(lookup[index][key])
    return estimates
