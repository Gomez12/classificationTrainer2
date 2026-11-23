"""Test LFM3 on two rival official definitions after a measured policy disagreement."""

import argparse
from collections import Counter, defaultdict
from importlib import import_module
import json
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from statistics import fmean, median
import sys
from time import monotonic, perf_counter

from archive_trial import reader
from breadth_trial import load_panel
from framework.datasets.registry import read_jsonl
from framework.experiments.runner import now
from framework.methodology.state import ROOT, digest, identifier, read_json, write_json
from framework.release_management.releases import verify
from long_trial import TASK, page
from source_route_replay_trial import count_outcome


def ranked_choice(score, conversation, candidates):
    scores, duration = score(conversation, len(candidates))
    first, second = sorted(scores, key=scores.get, reverse=True)[:2]
    return (None if first == "X" else candidates[ord(first) - ord("A")],
            scores[first] - scores[second], duration, scores)


def aligned_scores(comparisons, key):
    first, reverse = (row[key] for row in comparisons)
    return {"original": fmean((first["A"], reverse["B"])),
            "alternative": fmean((first["B"], reverse["A"])),
            "review": fmean((first["X"], reverse["X"]))}


def answer_prefix_scorer(model, prefix):
    """Score the single continuations of a completed assistant answer prefix."""
    letters = "ABX"
    continuations = [model.tokenizer.encode(f" {letter}", add_special_tokens=False) for letter in letters]
    if any(len(tokens) != 1 for tokens in continuations):
        raise ValueError("The pinned tokenizer must encode all three continuations as single tokens")
    indices = [tokens[0] for tokens in continuations]

    def score(conversation, count):
        if count != 2:
            raise ValueError("This controlled answer prefix supports exactly two choices")
        request = [*conversation, {"role": "assistant", "content": prefix}]
        encoded = model.tokenizer.apply_chat_template(
            request, tokenize=True, continue_final_message=True, enable_thinking=False,
            return_dict=True, return_tensors="pt",
        ).to(model.device)
        started = perf_counter()
        with model.torch.inference_mode():
            logits = model.model(**encoded, use_cache=False, logits_to_keep=1).logits[0, -1]
            values = logits[indices].tolist()
        return dict(zip(letters, values, strict=True)), perf_counter() - started

    return score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    spec = read_json(args.spec)
    folder, number = args.spec.parent, spec["round"]
    session = read_json(folder / "progress.json")
    controls = spec["pair_adjudication"]
    balance_positions = controls.get("balance_positions", False)
    neutral_control = balance_positions and controls.get("neutral_control", True)
    source = controls["source_round"]
    prior = session["rounds"][source - 1]
    paths = prior["diagnostics"]
    trace = (ROOT / paths["path"]).resolve()
    selection = TASK / f"experiments/configs/{identifier(spec['session'])}-{source:02}.json"
    if (source >= number or prior["status"] != "measured" or not prior.get("teacher_review")
            or not trace.is_relative_to(folder.resolve()) or digest(trace) != paths["sha256"]
            or digest(selection) != controls["config_sha256"]):
        raise ValueError("The baseline and challenger must be the complete reviewed paired predictions")
    prior_config = read_json(selection)
    if any(prior_config[key] != spec[key] for key in ("panels", "models", "sample_seed", "catalog_version")):
        raise ValueError("Adjudication requires the original model and matched sources")
    observed_lock = prior_config.get("predeclared_adjudication")
    if observed_lock and (observed_lock["method"] != "order_balanced" or not balance_positions
                          or neutral_control or observed_lock["minimum_gap"] != "sealed_runtime_policy"
                          or any(observed_lock[key] != controls[key] for key in ("prompt", "answer_prefix"))):
        raise ValueError("Confirmation requires the predeclared prompt, answer prefix, and score-gap policy")
    proof = (TASK / controls["prompt"]["path"]).resolve()
    if not proof.is_relative_to(TASK / "experiments/candidates") or digest(proof) != controls["prompt"]["sha256"]:
        raise ValueError("The experimental contrast instruction differs from its descriptor")
    instructions = proof.read_text(encoding="utf-8")
    bundle = ROOT / ".artifacts/releases/product-classification" / identifier(spec["bundle"])
    manifest = verify(bundle)
    if digest(bundle / "manifest.json") != prior["standalone_bundle"]["manifest_sha256"]:
        raise ValueError("The released runtime or catalog changed")
    cache = defaultdict(dict)
    for row in read_jsonl(trace):
        case = cache[row["suite"], row["id"]]
        if row["method"] in case or row.get("recorded_reference"):
            raise ValueError("Only fresh paired decisions can enter the focused stage")
        case[row["method"]] = row
    prefix = "pair_adjudication_runtime"
    parse = reader(bundle, prefix)
    engine = import_module(f"{prefix}.classifier").Classifier(bundle, args.model_dir)
    engine.warm()
    messages = import_module(f"{prefix}.semantic").messages
    prefill = controls.get("answer_prefix")
    score = answer_prefix_scorer(engine.model, prefill) if prefill else engine.model.choose
    if engine.model.device != prior["device"]:
        raise ValueError("Adjudication needs the same execution device")

    routes, totals = Counter(), defaultdict(Counter)
    position_bias = Counter()
    by_panel = defaultdict(lambda: defaultdict(Counter))
    times = []
    result = {"round": number, "hypothesis": spec["hypothesis"], "status": "running",
              "metrics": {}, "release_eligible": False, "started_at": now(), "device": engine.model.device}

    def publish(phase):
        result.update(phase=phase, updated_at=now(),
                      pair_adjudication={"totals": totals, "by_panel": by_panel, "routes": routes,
                      "position_bias": position_bias,
                      "median_seconds": median(times) if times else None},
                      peak_process_rss_bytes=getrusage(RUSAGE_SELF).ru_maxrss *
                      (1 if sys.platform == "darwin" else 1024))
        write_json(folder / f"result-{number:02}.json", result)
        page(TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html", session, result)

    publish("Loading the base and role disagreements")
    next_report = monotonic()
    with (folder / f"diagnostics-{number:02}.jsonl").open("x", encoding="utf-8") as output:
        for panel, descriptor in spec["panels"].items():
            rows, products = load_panel(descriptor, spec["sample_seed"], parse, engine, manifest, folder)
            for item in rows:
                if monotonic() >= args.deadline - 15:
                    result["status"] = "partial"
                    publish("Published matched decisions before the run boundary")
                    return
                pair = cache.pop((panel, item["id"]))
                base, role = pair["reference"], pair["challenger"]
                if any((row["expected"], row["group"]) != (item["expected"], item["group"]) for row in pair.values()):
                    raise ValueError("Source evidence and prior decisions refer to different examples")
                preferred = role["prediction"]
                rival = base["prediction"] or next((leaf for leaf in base["candidates"] if leaf != preferred), None)
                status = "preserved"
                chosen = base
                comparisons = []
                blank = []
                replay = {"order_balanced": base}
                if neutral_control:
                    replay["evidence_effect"] = base
                measurements = None
                if (preferred and preferred != base["prediction"] and rival and base["model_seconds"] is not None
                        and role["model_seconds"] is not None and base["status"] in {"classified", "needs_review"}):
                    if any(leaf not in engine.catalog.nodes or leaf.count("/") != 3 for leaf in (preferred, rival)):
                        raise ValueError("The focused choices must be valid and offered in the original experiment")
                    product = products[item["id"]]
                    for options in ((rival, preferred), (preferred, rival)):
                        comparisons.append(ranked_choice(score, messages(
                            instructions, product.evidence, engine.catalog, options), options))
                        if neutral_control:
                            blank.append(ranked_choice(score, messages(
                                instructions, "Product evidence unavailable.", engine.catalog, options), options))
                    times.append(sum(value[2] for value in comparisons + blank))
                    if all(leaf == preferred and margin >= engine.config["minimum_model_margin"]
                           for leaf, margin, *_ in comparisons):
                        language = engine.catalog.language("nl-NL", preferred)
                        if language is None:
                            raise ValueError("The adjudicated leaf lacks a verified catalog description")
                        engine.finish(product, "classified", detail=engine.catalog.result(preferred, language))
                        status, chosen = "supported_alternative", role
                    else:
                        status = "insufficient_pair_agreement"
                    if balance_positions:
                        observed = aligned_scores(comparisons, 3)
                        delta = observed["alternative"] - observed["original"]
                        review_gap = observed["alternative"] - observed["review"]
                        minimum = engine.config["minimum_model_margin"]
                        position_bias["real_first_both_orders"] += all(
                            max(values[3], key=values[3].get) == "A" for values in comparisons)
                        position_bias["balanced_prefers_alternative"] += delta > 0
                        advantages = {"order_balanced": delta}
                        measurements = {"observed": observed, "balanced_difference": delta,
                                        "review_difference": review_gap}
                        if neutral_control:
                            neutral = aligned_scores(blank, 3)
                            effect = delta - (neutral["alternative"] - neutral["original"])
                            position_bias["neutral_first_both_orders"] += all(
                                max(values[3], key=values[3].get) == "A" for values in blank)
                            position_bias["evidence_effect_prefers_alternative"] += effect > 0
                            advantages["evidence_effect"] = effect
                            measurements.update(neutral=neutral, evidence_difference=effect)
                        for name, advantage in advantages.items():
                            if min(advantage, review_gap) >= minimum:
                                replay[name] = role
                                position_bias[f"{name}_issued_alternative"] += 1
                        measurements["predictions"] = {name: value["prediction"] for name, value in replay.items()}
                routes[status] += 1
                outcomes = {"reference": base, "role": role, "adjudicated": chosen}
                if balance_positions:
                    outcomes.update(replay)
                for name, row in outcomes.items():
                    count_outcome(totals[name], row)
                    count_outcome(by_panel[panel][name], row)
                output.write(json.dumps({"suite": panel, "id": item["id"], "group": item["group"],
                    "expected": item["expected"], "validation_status": item.get("validation_status"),
                    "base_prediction": base["prediction"], "alternative": preferred,
                    "final_prediction": chosen["prediction"], "route": status,
                    "candidate_pair": [rival, preferred], "model_choices": [row[:3] for row in comparisons],
                    **({"position_scores": measurements} if balance_positions else {})}) + "\n")
                if monotonic() - next_report >= 15:
                    next_report = monotonic()
                    output.flush()
                    publish(f"Compared {sum(routes.values())} source records and {len(times)} disagreements")
    if cache:
        raise ValueError("The experiment omitted earlier paired records")
    result.update(status="measured", finished_at=now())
    publish("Saved measured focused choices and unchanged original dispositions")


if __name__ == "__main__":
    main()
