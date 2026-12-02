"""Score shortlisted ETIM classes with the product-level verification adapter."""

import torch

from .decisions import compact, label, safe_evidence


def verify_prompt(catalog, release, evidence, code, locale):
    current = catalog["Class"][code]
    title = label(current, locale)
    english = label(current, "en")
    group = catalog["Group"].get(current["group"])
    family = label(group, "en") if group else current["group"]
    captions = list(dict.fromkeys([title, english]))
    terms = [synonym for synonym in current.get("synonyms", ()) if compact(synonym) not in {
        compact(name) for name in captions}]
    fields = [label(catalog["Feature"][key], "en") for key in list(current["features"])[:4]]
    return ("Verify whether the proposed ETIM class identifies the item actually supplied. "
            "A part or accessory may be mentioned with its host product. "
            "Answer 001 if the proposed class fits, 002 if it does not fit, or X if evidence is insufficient.\n"
            f"ETIM {release}: {', '.join(captions)}. Catalog family: {family}. "
            f"Aliases: {', '.join(terms[:3])}. Example attributes: {', '.join(fields)}.\n"
            f"Product: {safe_evidence(evidence[:630])}\n001: Fits\n002: Does not fit")


def verifier_menu(finalists, shortlist, width):
    return list(dict.fromkeys([*finalists, *shortlist]))[:width]


def proposal_confidence(logits, rank_odds=True):
    reject = (torch.logsumexp(logits[:, [1, -1]], dim=1) if rank_odds else
              torch.maximum(logits[:, 1], logits[:, -1]))
    return (logits[:, 0] - reject).tolist()


def blend_prior(finalists, confidence):
    prior = torch.tensor([confidence[code] for code in finalists])
    return (prior - prior.mean()) / prior.std().clamp_min(.15)


def select_blend(finalists, logits, prior, margin, weight):
    values = torch.cat((logits[:len(finalists)] + weight * prior, logits[-1:]))
    ranked = values.topk(2)
    index = int(ranked.indices[0])
    if index < len(finalists) and ranked.values[0] - ranked.values[1] >= margin:
        return finalists[index]
    return None
