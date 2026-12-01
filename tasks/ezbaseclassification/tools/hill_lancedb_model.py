"""Score paired compact, one-prompt numeric, and staged candidate pools on F16 Metal."""

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
from math import exp, isfinite
from pathlib import Path
from statistics import median
from time import monotonic

from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_confidence_fit import rows
from hill_gguf_metal_measure import load_metal_model
from hill_model import assert_inputs, bounded_stop
from hill_review_suggestions_intake import suggestions
from hill_review_suggestions_metal import enable_review_options
from tasks.ezbaseclassification.deliverables.Cliscript.classify import (
    ABSTAIN, CHOICES, ReferenceClassifier, load_reference, prompt,
)
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.confidence_pasted_supplier import confidence_evidence
from teacher import FOLDER, PROGRESS, update_current

from runtime.catalog import terms
from runtime.ingest import Product


def native_scores(model, conversation, symbols):
    # Evaluate the prompt once. The existing scorer already exposes its final logits.
    _, seconds = model.choose(conversation, min(len(symbols), 8))
    logits = model.llama.llama_get_logits_ith(model.ctx, -1)
    scores = {}
    for symbol in (*symbols, ABSTAIN):
        forms = model.tokenizer.options.get(symbol)
        if forms is None:
            forms = tuple(dict.fromkeys(ids[0] for prefix in ("", " ", "\n")
                                       if len(ids := model.tokenizer.tokenizer.encode(
                                           prefix + symbol, add_special_tokens=False).ids) == 1))
            if not forms:
                raise ValueError(f"No single-token encoding for candidate {symbol}")
            model.tokenizer.options[symbol] = forms
        scores[symbol] = max(logits[index] for index in forms)
    if not all(map(isfinite, scores.values())):
        raise ValueError("Non-finite model score")
    return scores, seconds


def score_menu(classifier, product, menu, numeric=False):
    if not menu:
        return {}, {ABSTAIN: 0.0}, 0.0
    symbols = tuple(str(i) for i in range(1, len(menu) + 1)) if numeric else tuple(CHOICES[:len(menu)])
    instruction = classifier.instructions
    if numeric:
        instruction = instruction.replace("Return one uppercase choice letter only.",
                                          "Return only the exact numeric key of the best choice, without quotes, or X.")
    messages = prompt(product, classifier.catalog, menu, instruction, symbols=symbols,
                      unknown_choice_locales=classifier.recipe["catalog_option_aliases_for_unknown_language"])
    scores, seconds = native_scores(classifier.model, messages, symbols)
    return {path: scores[symbol] for path, symbol in zip(menu, symbols, strict=True)}, scores, seconds


def score_bracket(classifier, product, menu, anchor, finalists):
    # The same reference choice appears in every batch so scores can be compared to it.
    if not menu:
        return [], {}, {ABSTAIN: 0.0}, 0.0, 0
    anchor = anchor if anchor in menu else menu[0]
    challengers = [leaf for leaf in menu if leaf != anchor]
    margins = {}
    seconds = 0.0
    calls = 0
    for start in range(0, len(challengers), 7):
        batch = challengers[start:start + 7]
        offset = (start // 7) % (len(batch) + 1)
        batch.insert(offset, anchor)
        scores, raw, elapsed = score_menu(classifier, product, batch)
        boundary = max(scores[anchor], raw[ABSTAIN])
        margins.update({path: score - boundary for path, score in scores.items() if path != anchor})
        seconds += elapsed
        calls += 1
    ordered = sorted(challengers, key=margins.__getitem__, reverse=True)
    final = [anchor, *ordered[:finalists - 1]]
    scores, raw, elapsed = score_menu(classifier, product, final)
    return final, scores, raw, seconds + elapsed, calls + 1


def primary_baseline(classifier, product):
    start = monotonic()
    result = classifier.classify(product)
    entry = result["Classification"][0]
    detail = entry["EzBaseClassification"]
    reason = entry["Reason"]
    if entry["Status"] == "error":
        raise RuntimeError(f"The reference model returned an error: {reason}")
    prediction = "/".join(detail[f"Classification{depth}Id"] for depth in range(1, 5)) if detail else None
    return {"prediction": prediction, "reason": reason["Code"] if reason else None,
            "suggestions": suggestions(result), "seconds": monotonic() - start}


def measure_arm(classifier, product, menu, method, baseline):
    screened = len(menu)
    if method == "bracket":
        anchor = baseline["prediction"] or baseline.get("top")
        menu, scores, raw, seconds, calls = score_bracket(classifier, product, menu, anchor, 8)
    else:
        scores, raw, seconds = score_menu(classifier, product, menu, numeric=method == "numeric")
        calls = bool(menu)
    ranked = sorted(scores, key=scores.__getitem__, reverse=True)
    top = ranked[0] if ranked else None
    prediction = None
    reason = "no_candidates"
    gap = None
    if top:
        threshold = classifier.recipe["rank_margins"]["first" if top == menu[0] else "later"]
        runner_up = max(raw[ABSTAIN], scores[ranked[1]] if len(ranked) > 1 else raw[ABSTAIN])
        gap = scores[top] - runner_up
        reason = "ambiguous_product"
        if scores[top] <= raw[ABSTAIN]:
            reason = "no_supported_candidate"
        elif gap >= threshold:
            prediction = top
            reason = None
            evidence = confidence_evidence(product.evidence, terms)
            if classifier.sold_subject and classifier.sold_subject.contradicts(product.evidence, evidence, top):
                reason, prediction = "contradictory_product_context", None
    maximum = max(raw.values())
    total = sum(exp(value - maximum) for value in raw.values())
    options = [{"path": path, "score": exp(scores[path] - maximum) / total} for i, path in enumerate(ranked[:10])
               if i < 3 or scores[path] >= raw[ABSTAIN]]
    return {"screened": screened, "finalists": menu, "top": top, "ranked": ranked[:10], "prediction": prediction,
            "reason": reason, "suggestions": options, "scores": scores, "abstain_logit": raw[ABSTAIN],
            "margin": gap, "seconds": seconds, "forwards": calls}


def measure(classifier, case, arms, cached=None):
    product = Product(case.get("source", "frozen case"), case["id"], case["id"], None, case["evidence"], case["language"])
    prior = cached["outcomes"] if cached else {}
    baseline = prior["baseline"] if cached else primary_baseline(classifier, product)
    if product.language == "und" and classifier.choice_locale and classifier.choice_locale.match(product.evidence) == classifier.typed_locale:
        product = replace(product, language=classifier.typed_locale)
    choices = {"baseline": baseline}
    for name, spec in arms.items():
        if source := spec.get("cached_ranking"):
            menu = prior[source]["ranked"][:8]
        else:
            menu = case["menus"][spec["menu"]]
        anchor = choices.get("replayed_8", prior.get("replayed_8", baseline))
        choices[name] = measure_arm(classifier, product, menu, spec["method"], anchor)
    return {"id": case["id"], "group": case["group"], "expected": case["expected"], "cohort": case["cohort"],
            "format": case["format"], "language": case["language"], "source": case.get("source"),
            "reused_baseline": cached is not None, "outcomes": choices}


def load_baselines(config):
    if not (descriptor := config.get("baseline_cache")):
        return {}
    prior = read_json(ROOT / descriptor["configuration"])
    keys = ("models", "catalog", "native_scorer", "metal_runtime", "arms", "tokenizer", "context_tokens", "cpu_threads")
    if (any(prior.get(key) != config.get(key) for key in keys)
            or any(config["inputs"].get(path) != sha256 for path, sha256 in prior["inputs"].items())
            or prior["candidate_trace"] != config["candidate_trace"]):
        raise ValueError("Cached baselines are from different input or F16 fingerprints")
    return {row["id"]: row for row in rows(descriptor["trace"])}


def summarize(measured):
    counts = defaultdict(Counter)
    groups = defaultdict(Counter)
    latencies = defaultdict(list)
    for row in measured:
        expected = row["expected"]
        baseline = row["outcomes"]["baseline"]
        for arm, outcome in row["outcomes"].items():
            prediction = outcome["prediction"]
            options = [item["path"] for item in outcome["suggestions"]]
            counts[arm].update({"pairs": 1, "issued": bool(prediction), "eligible": bool(expected),
                                "correct": bool(expected and prediction == expected),
                                "wrong": bool(expected and prediction and prediction != expected),
                                "reviewed_controls": not expected and not prediction,
                                "controls": not expected, "top_one": bool(expected and expected == outcome.get("top")),
                                "top_ten": bool(expected and expected in outcome.get("ranked", ())),
                                "fully_screened": outcome.get("screened") == 200,
                                "forwards": outcome.get("forwards", 0), "candidate_rows": outcome.get("screened", 0),
                                "exact_gains": bool(expected and prediction == expected and baseline["prediction"] != expected),
                                "exact_losses": bool(expected and prediction != expected and baseline["prediction"] == expected)})
            if expected:
                groups[(arm, row["group"])].update({"eligible": 1, "correct": prediction == expected})
            if expected and baseline["reason"] == "ambiguous_product":
                counts[arm].update({"eligible_original_ambiguous": 1, "review_exact_top_one": expected in options[:1],
                                    "review_exact_top_three": expected in options[:3], "review_exact_offered": expected in options})
            latencies[arm].append(outcome["seconds"])
    for (arm, _), group in groups.items():
        counts[arm].update({"eligible_groups": 1, "group_weighted_correct": group["correct"] / group["eligible"]})
    for arm, values in latencies.items():
        counts[arm]["median_seconds"] = median(values)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    started = monotonic()
    progress = read_json(PROGRESS)
    stop = bounded_stop(started, config, progress, reserve=45)
    classifier = ReferenceClassifier(*load_reference(), "cpu")
    if classifier.catalog.version != config["catalog"] or classifier.base_reference != progress["model"]:
        raise ValueError("Wide scoring must use the pinned preview")
    cases = {case["id"]: case for case in rows(config["candidate_trace"])}
    cached = load_baselines(config)
    measured = []
    classifier.model = load_metal_model(config, "f16-metal")
    try:
        enable_review_options(classifier.model)
        for case_id in config["selection"]:
            if monotonic() >= stop:
                break
            measured.append(measure(classifier, cases[case_id], config["score_arms"], cached.get(case_id)))
            if len(measured) % 4 == 0:
                update_current(phase=f"Scored {len(measured)} matched F16 articles", device="f16-metal",
                               hill_metrics={"paired cases": len(measured)})
    finally:
        classifier.model.close()
    if not measured:
        raise TimeoutError("No complete paired product scored on F16 Metal")
    seconds = monotonic() - started
    cohort_names = sorted({row["cohort"] for row in measured})
    cohorts = {name: summarize([row for row in measured if row["cohort"] == name]) for name in cohort_names}
    path = FOLDER / f"{config['id']}.json"
    trace = persist(path.with_suffix(".jsonl.gz"), measured)
    write_json(path, {"catalog": classifier.catalog.version, "pairs": len(measured), "target": len(config["selection"]),
                      "independent_groups": len({row["group"] for row in measured}), "seconds": seconds,
                      "reused_baselines": sum(row["reused_baseline"] for row in measured),
                      "pairs_per_minute": 60 * len(measured) / seconds, "cohorts": cohorts, "trace": trace})
    update_current(phase=f"Scored {len(measured)} matched F16 articles", device="f16-metal",
                   scores=cohorts,
                   hill_metrics={"paired cases": len(measured), "pairs per minute": 60 * len(measured) / seconds},
                   provenance={"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)})


if __name__ == "__main__":
    main()
