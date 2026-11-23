"""Measure cache reuse across the two orderings of the same product comparison."""

import argparse
from collections import Counter, defaultdict
from importlib import import_module
import json
from pathlib import Path
from statistics import median
from time import perf_counter, monotonic

from archive_trial import reader
from breadth_trial import load_panel
from framework.experiments.runner import now
from framework.methodology.state import ROOT, digest, read_json, write_json
from framework.release_management.releases import verify
from long_trial import TASK, page
from position_balanced_fidelity_trial import measured_rows
from shared_choice_prefill import shared_choice_scores
from title_trial import predicted


class CaptureScores:
    def __init__(self, scorer):
        self.scorer = scorer
        self.calls = []

    def __call__(self, conversation, count):
        start = perf_counter()
        scores, model_seconds = self.scorer(conversation, count)
        self.calls.append((conversation, scores, perf_counter() - start))
        return scores, model_seconds


def encode(model, conversation):
    return model.tokenizer.apply_chat_template(
        [*conversation, {"role": "assistant", "content": "Selected option:"}],
        tokenize=True, continue_final_message=True, enable_thinking=False,
        return_dict=True, return_tensors="pt",
    ).to(model.device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    spec = read_json(args.spec)
    folder, number = args.spec.parent, spec["round"]
    session = read_json(folder / "progress.json")
    config = spec["shared_prefill"]
    previous = session["rounds"][config["fidelity_round"] - 1]
    if previous["candidate"] != config["candidate"] or previous["diagnostics"]["sha256"] != config["trace_sha256"]:
        raise ValueError("The selected package and decision trace must match the reviewed inference run")
    traced = measured_rows(folder, previous)
    selected = {key: row for key, row in traced.items() if row["role_comparison"].get("attempted")}
    required = {(panel, case) for panel, goal in spec["panels"].items() for case in goal["record_ids"]}
    if required != selected.keys():
        raise ValueError("The cache probe must cover all previously measured two-order decisions")
    descriptor = previous["candidate"]
    bundle = (ROOT / descriptor["path"]).resolve()
    if (not bundle.is_relative_to(ROOT / ".artifacts/releases/product-classification")
            or digest(bundle / "manifest.json") != descriptor["manifest_sha256"]):
        raise ValueError("The shared prefill package changed")
    manifest = verify(bundle)
    package = "shared_prefill_runtime"
    parse = reader(bundle, package)
    engine = import_module(f"{package}.classifier").Classifier(bundle, args.model_dir)
    engine.warm()
    if engine.model.device != previous["device"]:
        raise ValueError("The cache probe must use the same device as the sealed replay")
    comparator = import_module(f"{package}.role_comparison").RoleComparison(engine)
    original = CaptureScores(comparator.scorer)
    comparator.scorer = original
    engine.role_comparison = comparator
    compare = import_module(f"{package}.position_balanced").pair_choice
    minimum = engine.config["minimum_model_margin"]
    tokens = {letter: engine.model.tokenizer.encode(f" {letter}", add_special_tokens=False) for letter in "ABX"}
    if any(len(value) != 1 for value in tokens.values()):
        raise ValueError("The answer continuations no longer encode to single tokens")
    guard = config["precision_guard"]
    report = TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html"
    counts = Counter()
    timing = defaultdict(list)
    worst = defaultdict(float)
    result = {"round": number, "hypothesis": spec["hypothesis"], "status": "running", "started_at": now(),
              "metrics": {}, "candidate": descriptor, "device": engine.model.device, "release_eligible": False}

    def publish(phase):
        result.update(phase=phase, updated_at=now(), prefill={
            "pairs": counts, "median_seconds": {name: median(values) for name, values in timing.items()},
            "maximum_deltas": worst})
        write_json(folder / f"result-{number:02}.json", result)
        page(report, session, result)

    publish("Comparing exact two-order prompts with and without shared model state")
    last = monotonic()
    with (folder / f"diagnostics-{number:02}.jsonl").open("x", encoding="utf-8") as trace:
        for panel, goal in spec["panels"].items():
            rows, products = load_panel(goal, spec["sample_seed"], parse, engine, manifest, folder)
            for row in rows:
                if monotonic() >= args.deadline - 18:
                    result["status"] = "partial"
                    publish("Saved complete two-order cache probes at the review boundary")
                    return
                saved = selected[panel, row["id"]]
                original.calls.clear()
                outcome, diagnostics = engine.classify(products[row["id"]])
                if predicted(outcome) != (saved["status"], saved["actual"]) or len(original.calls) != 2:
                    raise ValueError("The candidate did not reproduce this earlier product comparison")
                first, reverse = original.calls
                baseline = first[2] + reverse[2]
                old_decision, old_gap = compare(first[1], reverse[1], minimum)
                if old_decision != diagnostics["role_comparison"]["accepted"]:
                    raise ValueError("The archived logits do not reproduce the candidate gate")
                start = perf_counter()
                inputs = [encode(engine.model, arm[0]) for arm in original.calls]
                scores, _, shared = shared_choice_scores(engine.model, *inputs, tokens)
                elapsed = perf_counter() - start
                new_decision, new_gap = compare(*scores, minimum)
                gap_delta = abs(old_gap - new_gap)
                logits_delta = max(abs(current[letter] - arm[1][letter])
                                   for current, arm in zip(scores, original.calls, strict=True) for letter in tokens)
                fallback = abs(new_gap - minimum) <= guard
                counts["cases"] += 1
                counts["plain_decision_matches"] += old_decision == new_decision
                counts["guarded_decision_matches"] += fallback or old_decision == new_decision
                counts["fallbacks"] += fallback
                counts["closer_than_observed_error"] += gap_delta > guard
                counts["faster"] += elapsed < baseline
                worst["max_logit_delta"] = max(worst["max_logit_delta"], logits_delta)
                worst["decision_gap_delta"] = max(worst["decision_gap_delta"], gap_delta)
                for name, seconds in (("plain", baseline), ("shared", elapsed),
                                      ("with_safety_fallback", elapsed + baseline * fallback)):
                    timing[name].append(seconds)
                trace.write(json.dumps({"suite": panel, "id": row["id"], "plain_seconds": baseline,
                                        "shared_seconds": elapsed, "prefix_tokens": shared,
                                        "old_gap": old_gap, "new_gap": new_gap, "fallback": fallback,
                                        "logit_delta": logits_delta, "changed": old_decision != new_decision}) + "\n")
                if monotonic() - last >= 15:
                    last = monotonic()
                    trace.flush()
                    publish(f"Measured {counts['cases']} shared-prefill comparison pairs")
    result.update(status="measured", finished_at=now())
    publish("Saved paired cache timing, score drift, and decision parity")


if __name__ == "__main__":
    main()
