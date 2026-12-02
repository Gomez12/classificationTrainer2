"""Replay staged wide-menu safeguards on previously scored matched panels."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean
from time import perf_counter

from framework.methodology.state import ROOT, read_json, write_json
from teacher_compound_corroboration import CompoundEvidence, ranked
from teacher_context_prior import verify
from teacher_explicit_review import ExplicitReview, update
from teacher_five_order_policy import apply, order_summary
from teacher_five_scope import decision
from teacher_wide_numeric import Catalog
from teacher_wide_order_stability import pair


ARMS = ("reference", "previous-agreement", "guarded-agreement", "guarded-neutral", "guarded-neutral-compound")


def neutral_changes(entry, fingerprint):
    if "neutral_result" not in entry:
        return {}
    rows = read_json(ROOT / entry["neutral_result"])["cohorts"][entry["neutral_panel"]]
    result, = (row for row in rows if row["setting"] == fingerprint)
    changes = {case["id"]: case for case in result["changes"]}
    if len(changes) != len(result["changes"]):
        raise ValueError("Duplicate neutral result changes")
    return changes


def compound_choice(compound, evidence, row, first, second):
    candidate = compound.path(evidence)
    if not candidate or candidate[1] != 1:
        return None
    path, _ = candidate
    leader, confidence = ranked(row)[0]
    if leader == path and confidence - row["scores"]["combined"][0] >= .5:
        if all(path in {item[0] for item in ranked(order)[:2]} for order in (first, second)):
            return path
    return None


def cohort(catalog, review, compound, config, entry):
    articles = read_json(ROOT / entry["source"])
    book = read_json(ROOT / entry["scores"])
    if (book["adapters"]["reference"], book["catalog"], book["width"]) != (
            config["reference"], catalog.version, config["width"]):
        raise ValueError("Reference scores are incompatible")
    panel = entry["panel"]
    first, second = (book["panels"][panel + suffix]["cases"] for suffix in ("", "-alternate"))
    combined = pair(first, second, "reference", .5)
    changes = neutral_changes(entry, config["neutral_setting"])
    metrics = {arm: Counter(eligible=0, exact=0, wrong=0, abstained=0, controls=0, reviewed=0) for arm in ARMS}
    families = {arm: defaultdict(list) for arm in ARMS}
    slices = defaultdict(lambda: {arm: Counter() for arm in ARMS})
    activations = Counter()
    evidence = []
    seen = set()
    for source, a, b, aligned in zip(articles, first, second, combined, strict=True):
        if any(source[key] != aligned[key] for key in ("id", "paths", "expected")):
            raise ValueError("The source and score rows do not align")
        row_id = source["id"]
        if row_id in seen:
            raise ValueError("Duplicate case ID")
        seen.add(row_id)
        original = decision(aligned)
        previous, _ = apply(order_summary(a), order_summary(b), original, config["agreement"])
        explicit = review.applies(source["evidence"], source["language"], source["paths"])
        corrected = original
        if change := changes.get(row_id):
            if any(change[key] != value for key, value in (("before", original), ("expected", source["expected"]))):
                raise ValueError("A neutral decision changed from the frozen comparison")
            corrected = change["after"]
        guarded = None if explicit else previous
        neutral = None if explicit else corrected if original is not None else previous
        candidate = compound_choice(compound, source, aligned, a, b) if neutral is None and not explicit else None
        decisions = original, previous, guarded, neutral, candidate or neutral
        expected = source["expected"]
        activations.update(explicit_eligible=explicit and bool(expected), explicit_review=explicit and not expected,
                           compound=bool(candidate))
        condition = source.get("condition", "overall")
        for arm, path in zip(ARMS, decisions, strict=True):
            update(metrics[arm], expected, path)
            update(slices[condition][arm], expected, path)
            if expected:
                family = source.get("family") or expected.rsplit("/", 1)[0]
                families[arm][family].append(path == expected)
        if len(set(decisions)) > 1:
            evidence.append({"id": row_id, "expected": expected, "condition": condition,
                             "decisions": dict(zip(ARMS, decisions, strict=True))})
    if not changes.keys() <= seen:
        raise ValueError("A prior result refers to an absent article")
    return {"metrics": metrics, "by_condition": slices, "activations": activations,
            "group_weighted_exact": {arm: sum(map(fmean, groups.values())) for arm, groups in families.items()},
            "families": len(families["reference"]), "changes": evidence, "cases": len(articles)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = read_json(parser.parse_args().config)
    verify(config)
    started = perf_counter()
    catalog = Catalog(ROOT / config["catalog"])
    review = ExplicitReview(catalog)
    compound = CompoundEvidence(catalog)
    results = {name: cohort(catalog, review, compound, config, entry) for name, entry in config["cohorts"].items()}
    write_json(ROOT / config["output"], {"cohorts": results, "paired_cases": sum(x["cases"] for x in results.values()),
                                         "seconds": perf_counter() - started})


if __name__ == "__main__":
    main()
