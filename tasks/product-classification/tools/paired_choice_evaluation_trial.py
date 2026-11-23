"""Compare fitted and unadapted comparators on the same recorded live alternatives."""

import argparse
from collections import Counter, defaultdict
from importlib import import_module
import json
from pathlib import Path
from statistics import median
from time import monotonic

from adapter_trials import load_adapter, verified_adapter_directory
from archive_trial import reader
from breadth_trial import load_panel
from framework.experiments.runner import now
from framework.methodology.state import ROOT, digest, identifier, read_json, write_json
from framework.release_management.releases import verify
from long_trial import TASK, page
from position_balanced_fidelity_trial import measured_rows
from source_route_replay_trial import count_outcome


def resolved(ordinary, alternative, scores, minimum):
    margin = scores[1] - max(scores[0], scores[2])
    return (alternative if margin >= minimum else ordinary), margin


def observe_pair(counts, row, scores):
    counts["comparisons"] += 1
    original, alternative = row["candidate_pair"]
    if row["expected"]:
        index = {original: 0, alternative: 1}.get(row["expected"], 2)
        counts["offered_correct"] += index != 2
        counts["supervised_alternative"] += index == 1
    elif row["validation_status"] != "unresolved":
        index = 2
    else:
        return
    counts["scorable"] += 1
    chosen = max(range(3), key=scores.__getitem__)
    counts["pair_exact"] += chosen == index
    if index == 2:
        counts["review_targets"] += 1
        counts["pair_review"] += chosen == 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True, type=Path)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--deadline", required=True, type=float)
    args = parser.parse_args()
    spec = read_json(args.spec)
    folder, number = args.spec.parent, spec["round"]
    session = read_json(folder / "progress.json")
    controls = spec["paired_adapter_evaluation"]
    scored = session["rounds"][controls["pair_round"] - 1]
    prior = session["rounds"][controls["baseline_round"] - 1]
    trained = session["rounds"][controls["fit_round"] - 1]
    if (not trained.get("teacher_review") or trained["status"] not in {"measured", "partial"}
            or scored["diagnostics"]["sha256"] != controls["pair_trace_sha256"]
            or prior["diagnostics"]["sha256"] != controls["baseline_trace_sha256"]):
        raise ValueError("The fit and previous paired measurements must match the declared evidence")
    old_configuration = read_json(TASK / "experiments/configs" /
                                  f"{identifier(spec['session'])}-{scored['round']:02}.json")
    if (old_configuration["panels"] != spec["panels"] or old_configuration["sample_seed"] != spec["sample_seed"]
            or old_configuration["pair_adjudication"]["source_round"] != prior["round"]
            or old_configuration["pair_adjudication"]["answer_prefix"] != "Selected option:"):
        raise ValueError("The earlier full comparison uses a different panel or answer prefix")
    sources = measured_rows(folder, scored)
    reference = measured_rows(folder, prior, "reference")
    alternative = measured_rows(folder, prior, "challenger")
    if (sources.keys() != reference.keys() or sources.keys() != alternative.keys()
            or len(sources) != sum(goal["count"] for goal in spec["panels"].values())):
        raise ValueError("The frozen alternatives do not fully cover the selected cohort")
    descriptor = trained["candidate"]
    bundle = (ROOT / descriptor["path"]).resolve()
    if (not bundle.is_relative_to(ROOT / ".artifacts/releases/product-classification")
            or digest(bundle / "manifest.json") != descriptor["manifest_sha256"]
            or descriptor["release_id"] != spec["reference"]["release"]
            or descriptor["manifest_sha256"] != spec["reference"]["manifest_sha256"]):
        raise ValueError("The evaluation package differs from the training comparator")
    manifest = verify(bundle)
    if manifest["base_release"] != prior["standalone_bundle"]["release_id"]:
        raise ValueError("The archived competing routes use a different classifier base")
    namespace = "paired_choice_adapter_evaluation"
    parse = reader(bundle, namespace)
    engine = import_module(f"{namespace}.classifier").Classifier(bundle, args.model_dir)
    engine.warm()
    model = engine.model
    if model.device != trained["device"] or model.device != scored["device"]:
        raise ValueError("Measured comparator arms require matching execution devices")
    directions = spec["paired_adapter_evaluation"]["checkpoints"]
    if not directions:
        raise ValueError("Expected at least one measured adapter")
    for index, (name, descriptor) in enumerate(directions.items()):
        step = str(descriptor["steps"])
        if (trained["checkpoints"][step] != descriptor or descriptor["dataset_sha256"] != trained["adapter"]["dataset_sha256"]
                or name != f"step_{step}"):
            raise ValueError("A selected adapter differs from a saved weight checkpoint")
        if index == 0:
            model.model = load_adapter(ROOT, model.model, descriptor, name)
        else:
            location = verified_adapter_directory(ROOT, descriptor)
            model.model.load_adapter(location, name, is_trainable=False, local_files_only=True)
    scorer = import_module(f"{namespace}.position_balanced")
    score = scorer.answer_prefix_scorer(model, "Selected option:")
    messages = import_module(f"{namespace}.semantic").messages
    instructions = (bundle / "instructions/compare-two-options.md").read_text(encoding="utf-8")
    if digest(bundle / "instructions/compare-two-options.md") != old_configuration["pair_adjudication"]["prompt"]["sha256"]:
        raise ValueError("The trained adapter must be compared using the unchanged original prompt")
    minimum = engine.config["minimum_model_margin"]

    quality = defaultdict(Counter)
    panels = defaultdict(lambda: defaultdict(Counter))
    pair_quality = defaultdict(Counter)
    transitions = defaultdict(Counter)
    observations = defaultdict(list)
    counts = Counter()
    report = TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html"
    result = {"round": number, "hypothesis": spec["hypothesis"], "status": "running", "started_at": now(),
              "metrics": {}, "device": model.device, "release_eligible": False,
              "checkpoints_evaluated": directions, "threshold": minimum}

    def publish(phase):
        result.update(phase=phase, updated_at=now(), paired_adapter_comparison={
            "quality": quality, "pairs": pair_quality, "transitions": transitions,
            "panels": panels, "counts": counts,
            "median_pair_seconds": {name: median(values) for name, values in observations.items()},
        })
        write_json(folder / f"result-{number:02}.json", result)
        page(report, session, result)

    publish("Replaying identical two-category alternatives with the verified fitted weights")
    last = monotonic()
    with (folder / f"diagnostics-{number:02}.jsonl").open("x", encoding="utf-8") as trace:
        for panel, outcome in spec["panels"].items():
            rows, products = load_panel(outcome, spec["sample_seed"], parse, engine, manifest, folder)
            for row in rows:
                if monotonic() >= args.deadline - 24:
                    result["status"] = "partial"
                    publish("Saved complete fitted and unadapted comparisons at the review boundary")
                    return
                key = panel, row["id"]
                saved, ordinary, proposed = sources[key], reference[key], alternative[key]
                if any((item["expected"], item["group"]) != (row["expected"], row["group"])
                       for item in (saved, ordinary, proposed)):
                    raise ValueError("A fitted comparison changed the reserved evaluation evidence")
                if (saved["base_prediction"], saved["alternative"]) != (ordinary["prediction"], proposed["prediction"]):
                    raise ValueError("The archived compared alternatives differ")
                outcomes = {"reference": ordinary, "unadapted": ordinary}
                comparative = {}
                if original := saved["position_scores"]:
                    counts["paired_articles"] += 1
                    rival, preferred = saved["candidate_pair"]
                    if preferred != proposed["prediction"] or any(value not in engine.catalog.nodes for value in (rival, preferred)):
                        raise ValueError("The two checked official choices must be unchanged")
                    held = original["observed"]
                    first = [held[key] for key in ("original", "alternative", "review")]
                    outcomes["unadapted"], gap = resolved(ordinary, proposed, first, minimum)
                    if outcomes["unadapted"]["prediction"] != original["predictions"]["order_balanced"]:
                        raise ValueError("The recorded unadapted decision no longer reproduces")
                    observe_pair(pair_quality["unadapted"], saved, first)
                    comparative["unadapted"] = {"scores": first, "gap": gap}
                    product = products[row["id"]]
                    order = (rival, preferred)
                    first_order, second_order = [messages(instructions, product.evidence, engine.catalog, case)
                                                 for case in (order, order[::-1])]
                    for name in directions:
                        model.model.set_adapter(name)
                        one, time_one = score(first_order, 2)
                        two, time_two = score(second_order, 2)
                        aligned = scorer.aligned_scores(one, two)
                        outcomes[name], gap = resolved(ordinary, proposed, aligned, minimum)
                        observe_pair(pair_quality[name], saved, aligned)
                        observations[name].append(time_one + time_two)
                        comparative[name] = {"scores": aligned, "gap": gap, "seconds": time_one + time_two}
                else:
                    outcomes.update({name: ordinary for name in directions})
                counts["articles"] += 1
                for name, output in outcomes.items():
                    count_outcome(quality[name], output)
                    count_outcome(panels[panel][name], output)
                    if name in directions and row["expected"]:
                        expected = row["expected"]
                        before, after = outcomes["unadapted"]["prediction"] == expected, output["prediction"] == expected
                        transitions[name]["gained"] += after and not before
                        transitions[name]["lost"] += before and not after
                trace.write(json.dumps({"suite": panel, "id": row["id"], "group": row["group"],
                    "expected": row["expected"], "validation_status": saved["validation_status"],
                    "choices": saved["candidate_pair"], "scoring": comparative,
                    "outputs": {name: {k: output[k] for k in ("status", "prediction")} for name, output in outcomes.items()}}) + "\n")
                if monotonic() - last >= 15:
                    last = monotonic()
                    trace.flush()
                    publish(f"Evaluated {counts['paired_articles']} exact paired prompts on all registered arms")
    result.update(status="measured", finished_at=now())
    publish("Saved policy-level correctness, review outcomes and focused pairing results")


if __name__ == "__main__":
    main()
