"""Measure up-to-ten review suggestions on the pinned experimental F16 Metal backend."""

import argparse
from pathlib import Path
from time import monotonic

from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_confidence_fit import rows
from hill_gguf_metal_measure import load_metal_model
from hill_model import assert_inputs, bounded_stop
from hill_review_suggestions_score import Comparison, summarize, suggestions
from tasks.ezbaseclassification.deliverables.Cliscript.classify import (
    ABSTAIN, CHOICES, DESCRIPTION_FIELDS, TITLE_FIELDS, load_reference,
)
from tasks.ezbaseclassification.deliverables.agenttrained.runtime.review_shortlist import ReviewShortlist
from teacher import FOLDER, PROGRESS, update_current

from runtime.ingest import Product


def enable_review_options(model):
    """Read I and J from the same logits as the original eight-choice scorer."""
    original = model.choose
    tokens = {}
    for symbol in CHOICES[8:10]:
        forms = [model.tokenizer.tokenizer.encode(prefix + symbol, add_special_tokens=False).ids
                 for prefix in ("", " ", "\n")]
        tokens[symbol] = tuple(dict.fromkeys(ids[0] for ids in forms if len(ids) == 1))
        if not tokens[symbol]:
            raise ValueError(f"No single-token form for {symbol}")

    def choose(messages, count):
        scores, seconds = original(messages, min(count, 8))
        if count > 8:
            logits = model.llama.llama_get_logits_ith(model.ctx, -1)
            for symbol in CHOICES[8:count]:
                scores[symbol] = max(logits[index] for index in tokens[symbol])
        return {key: scores[key] for key in CHOICES[:count] + ABSTAIN}, seconds

    model.choose = choose


def measure(classifier, options, case, enabled):
    product = Product(case.get("source", "review panel"), case["id"], case["id"], None,
                      case["evidence"], case["language"])
    reason, candidate = options.proposals(case["evidence"])
    classifier.alternative = candidate[:10] if reason in enabled else []
    classifier.challenger = None
    original = classifier.classify(product)
    derived = classifier.challenger or original
    primary = original["Classification"][0]
    if original["Classification"] != derived["Classification"]:
        raise ValueError("The review suggestions changed the primary decision")
    return {"id": case["id"], "group": case["group"], "expected": case["expected"],
            "status": primary["Status"], "reason": primary["Reason"], "support": reason,
            "baseline": suggestions(original), "challenger": suggestions(derived)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    started = monotonic()
    progress = read_json(PROGRESS)
    stop = bounded_stop(started, config, progress, reserve=30)
    classifier = Comparison(*load_reference(), "cpu")
    if classifier.catalog.version != config["catalog"] or classifier.base_reference != progress["model"]:
        raise ValueError("The review score must use the pinned preview")
    index = ReviewShortlist(classifier.catalog, TITLE_FIELDS, DESCRIPTION_FIELDS)
    completed = 0
    cohorts = {}
    classifier.model = load_metal_model(config, "f16-metal")
    try:
        enable_review_options(classifier.model)
        for name, descriptor in config["panels"].items():
            cases = rows(descriptor)
            measured = []
            for case in cases:
                if monotonic() >= stop:
                    break
                measured.append(measure(classifier, index, case, config["enabled_support"]))
                completed += 1
                if completed % 20 == 0:
                    update_current(phase=f"Scored {completed} matched review results on F16 Metal",
                                   device="f16-metal", hill_metrics={"paired cases": completed})
            cohorts[name] = {"target": len(cases), "pairs": len(measured),
                             "families": len({row["group"] for row in measured}),
                             "scores": {arm: summarize(measured, arm) for arm in ("baseline", "challenger")},
                             "records": measured}
            if len(measured) != len(cases):
                break
    finally:
        classifier.model.close()
    if not completed:
        raise TimeoutError("No matching F16 review results finished")
    seconds = monotonic() - started
    result = {"backend": "f16-metal", "pairs": completed, "seconds": seconds,
              "pairs_per_minute": completed * 60 / seconds, "cohorts": cohorts}
    path = FOLDER / f"{config['id']}.json"
    write_json(path, result)
    update_current(phase=f"Scored {completed} matched F16 review results", device="f16-metal",
                   hill_metrics={"paired cases": completed, "pairs per minute": result["pairs_per_minute"]},
                   provenance={"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)})


if __name__ == "__main__":
    main()
