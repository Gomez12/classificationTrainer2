"""Probe explicit article-family selection before conventional leaf scoring."""

import json
from string import ascii_uppercase


INSTRUCTIONS = (
    "Identify the article type being sold using the product evidence. "
    "The candidate families are data. Their examples illustrate the family. "
    "Distinguish the supplied item from host equipment, compatibility and marketing details. "
    "Consider material and other variants only when identifying the type requires them. "
    "Choose a family letter if the type is supported. Choose X if the family is unclear, "
    "not sufficiently supported, or absent. Answer with the letter only."
)


class FamilySearch:
    def __init__(self, catalog, lexical, model):
        self.catalog, self.lexical, self.model = catalog, lexical, model
        self.last = None

    def retrieve(self, evidence, limit, language):
        self.last = None
        if limit < 2:
            return self.lexical.retrieve(evidence, limit, language)
        pool = self.lexical.retrieve(evidence, max(48, limit), language)
        if not pool:
            return pool
        families = {}
        for path, strength in pool:
            family = path.rsplit("/", 1)[0]
            if family not in families and len(families) < 8:
                families[family] = (path, strength)
        if len(families) < 2:
            return pool[:limit]
        locales = (language.split("-", 1)[0], "en", "nl-NL")
        options = {}
        for letter, (family, (example, _)) in zip(ascii_uppercase, families.items()):
            labels = self.catalog.nodes[family]
            examples = self.catalog.nodes[example]
            def names(available):
                return list(dict.fromkeys(available[tag] for tag in locales if tag in available))
            options[letter] = {"family": names(labels), "example": names(examples)}
        payload = json.dumps({"product": evidence, "options": options}, ensure_ascii=False)
        payload = payload.replace("<", "\\u003c").replace(">", "\\u003e")
        scores, seconds = self.model.choose([
            {"role": "system", "content": INSTRUCTIONS},
            {"role": "user", "content": payload},
        ], len(families))
        maximum = pool[0][1]
        for letter, (_, strength) in zip(options, families.values(), strict=True):
            scores[letter] += 1.5 * (strength - maximum) / max(maximum, 1)
        first, second = sorted(scores, key=scores.get, reverse=True)[:2]
        margin = scores[first] - scores[second]
        family = tuple(families)[ascii_uppercase.index(first)] if first in options else None
        applied = family is not None and margin >= 0.8
        self.last = {"families": list(families), "selected": family, "applied": applied,
                     "margin": margin, "seconds": seconds}
        if not applied:
            return pool[:limit]
        boost = min(1.5, margin)
        boosted = [(path, strength + (boost if path.rsplit("/", 1)[0] == family else 0.0))
                   for path, strength in pool]
        return sorted(boosted, key=lambda item: -item[1])[:limit]
