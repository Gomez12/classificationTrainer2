"""Retrieval and constrained scoring policies for the extended Teacher experiment."""

from collections import Counter, defaultdict
from dataclasses import replace
from importlib.util import module_from_spec, spec_from_file_location

from title_trial import PROTOTYPE, predicted
from runtime.retrieval import evidence_terms
from runtime.semantic import ABSTAIN, CHOICES, messages


spec = spec_from_file_location("runtime.title_search", PROTOTYPE / "title_search.py")
title_module = module_from_spec(spec)
spec.loader.exec_module(title_module)
title_evidence = title_module.title_evidence
leaf_head = title_module.leaf_head


class SearchPolicy:
    def __init__(self, catalog, base, policy, original_evidence=None):
        self.catalog, self.base, self.policy = catalog, base, policy
        self.original_evidence = original_evidence

    def retrieve(self, evidence, limit, language):
        if self.original_evidence is not None:
            evidence = self.original_evidence
        policy = self.policy
        titles, descriptors, context = title_evidence(evidence)
        size = max(40, limit * 4)
        views = [(1.0, self.base.retrieve(evidence, size, language))]
        primary = " ".join(titles + descriptors)
        weight = policy.get("title_weight", 0)
        if primary and (descriptors or context) and weight:
            views.append((weight, self.base.retrieve(primary, size, language)))
            if policy.get("name_weight") and len(titles) > 1:
                views.append((policy["name_weight"], self.base.retrieve(titles[-1], size, language)))
        if len(views) == 1 and not policy.get("siblings") and not policy.get("head_boost"):
            return views[0][1][:limit]
        points = defaultdict(float)
        scale = max((ranking[0][1] for _, ranking in views if ranking), default=0.0)
        for weight, ranking in views:
            ceiling = ranking[0][1] if ranking else 1.0
            for rank, (path, score) in enumerate(ranking, 1):
                part = score / ceiling if policy.get("score_fusion") else 12 / (11 + rank)
                points[path] += (weight * part) / sum(item[0] for item in views)
        anchors = set(evidence_terms(primary))
        strength = policy.get("head_boost", 0)
        if strength and anchors:
            for path in points:
                if any(anchors & evidence_terms(leaf_head(label)).keys()
                       for label in self.catalog.nodes[path].values()):
                    points[path] += strength
        ranked = sorted(points, key=lambda path: (-points[path], path))
        chosen, overflow = [], []
        parents = Counter()
        for path in ranked:
            parent = path.rsplit("/", 1)[0]
            if policy.get("siblings") and parents[parent] >= policy["siblings"]:
                overflow.append(path)
            else:
                chosen.append(path)
                parents[parent] += 1
        return [(path, scale * points[path]) for path in (chosen + overflow)[:limit]]


def compact(product, cap):
    if not cap:
        return product
    titles, descriptors, context = title_evidence(product.evidence)
    if not titles or not (descriptors or context):
        return product
    primary = " | ".join(f"Name: {title}" for title in titles + descriptors)
    remainder = " | ".join(context)
    return replace(product, evidence=(primary + (" | " + remainder if remainder else ""))[:cap])


def classify(engine, base_search, default_config, default_instructions, product, policy):
    engine.config = dict(default_config)
    for source, field in (
        ("window", "hybrid_limit"), ("margin", "minimum_model_margin"),
        ("lexical_weight", "fusion_lexical_weight"), ("abstain_cap", "fusion_abstain_bias_cap"),
        ("retrieval_floor", "minimum_retrieval_score"),
    ):
        if source in policy:
            engine.config[field] = policy[source]
    engine.instructions = default_instructions + policy.get("instruction", "")
    bounded = compact(product, policy.get("prompt_cap"))
    original = product.evidence if bounded is not product else None
    engine.search = SearchPolicy(engine.catalog, base_search, policy, original) if policy else base_search
    result, details = engine.classify(bounded)
    status, leaf = predicted(result)
    if policy.get("consensus") and leaf is not None and len(details["candidates"]) > 1:
        reverse = list(reversed(details["candidates"]))
        prompt = messages(engine.instructions, bounded.evidence, engine.catalog, reverse)
        scores, duration = engine.model.choose(prompt, len(reverse))
        letter = max(scores, key=scores.get)
        confirmed = None if letter == ABSTAIN else reverse[CHOICES.index(letter)]
        details["seconds"] += duration
        if confirmed != leaf:
            result = engine.finish(product, "needs_review", "candidate_order_disagreement")
            status, leaf = predicted(result)
    return status, leaf, details
