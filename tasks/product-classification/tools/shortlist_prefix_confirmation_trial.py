"""Check the locked main-choice policy on separately reserved products."""

import argparse
from collections import Counter, defaultdict
from importlib import import_module
import json
from pathlib import Path
from statistics import median
from time import monotonic

from archive_trial import reader
from breadth_trial import load_panel
from framework.experiments.runner import now
from framework.methodology.state import ROOT, digest, read_json, write_json
from framework.release_management.releases import verify
from full_shortlist_prefix_trial import PrefixChoice
from long_trial import TASK, page
from position_balanced_fidelity_trial import measured_rows
from shortlist_margin_replay_trial import published_choice
from source_route_replay_trial import count_outcome
from title_trial import predicted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    spec = read_json(args.spec)
    folder, number = args.spec.parent, spec["round"]
    session = read_json(folder / "progress.json")
    controls = spec["prefix_confirmation"]
    replay = session["rounds"][controls["replay_round"] - 1]
    development = session["rounds"][controls["development_round"] - 1]
    frame = session["rounds"][controls["freeze_round"] - 1]
    if (replay["status"] != "measured" or not replay.get("teacher_review") or not frame.get("teacher_review")
            or controls["threshold"] not in replay["shortlist_margin_replay"]["feasible"]
            or spec["panels"] != frame["native_review_freeze"]["panels"]["confirmation"]):
        raise ValueError("Confirm only the reviewed policy on its independently reserved scope")
    blocked = {row["group"] for row in measured_rows(folder, development).values()}
    descriptor = development["standalone_bundle"]
    bundle = (ROOT / descriptor["path"]).resolve()
    if (not bundle.is_relative_to(ROOT / ".artifacts/releases/product-classification")
            or digest(bundle / "manifest.json") != descriptor["manifest_sha256"]
            or descriptor["manifest_sha256"] != spec["reference"]["manifest_sha256"]):
        raise ValueError("The sealed reference has changed")
    manifest = verify(bundle)
    namespace = "full_shortlist_prefix_confirmation_runtime"
    parse = reader(bundle, namespace)
    engine = import_module(f"{namespace}.classifier").Classifier(bundle, args.model_dir)
    engine.warm()
    if engine.model.device != development["device"]:
        raise ValueError("Confirmation requires the same scoring device as the calibration")
    prefix_type = import_module(f"{namespace}.prefix_cache_options").PrefixCacheOptions
    ordinary = engine.model.choose
    ordinary_cache = prefix_type(engine.model)
    alternate_cache = prefix_type(engine.model)
    alternate_cache.enabled = False
    scorer = PrefixChoice(engine.model, controls["answer_prefix"])
    scorer.balanced = True
    quality = defaultdict(Counter)
    panels = defaultdict(lambda: defaultdict(Counter))
    timing = defaultdict(list)
    changes = Counter()
    used_groups = set()
    result = {"round": number, "hypothesis": spec["hypothesis"], "status": "running", "started_at": now(),
              "metrics": {}, "device": engine.model.device, "standalone_bundle": descriptor, "release_eligible": False}
    report = TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html"

    def publish(phase):
        result.update(phase=phase, updated_at=now(), prefix_confirmation={
            "threshold": controls["threshold"], "quality": quality, "panels": panels, "changed": changes,
            "groups": len(used_groups), "median_seconds": {key: median(values) for key, values in timing.items()},
        })
        write_json(folder / f"result-{number:02}.json", result)
        page(report, session, result)

    publish("Evaluating the frozen decision policy on independent native product groups")
    checkpoint = monotonic()
    with (folder / f"diagnostics-{number:02}.jsonl").open("x", encoding="utf-8") as trace:
        for panel, goal in spec["panels"].items():
            rows, products = load_panel(goal, spec["sample_seed"], parse, engine, manifest, folder)
            for row in rows:
                if monotonic() >= args.deadline - 24:
                    result["status"] = "partial"
                    publish("Saved completed confirmation pairs before the review boundary")
                    return
                product = products[row["id"]]
                group = row["group"]
                if group in blocked:
                    raise ValueError("Calibration and confirmation share a product group")
                ordinary_first = quality["reference"]["cases"] % 2 == 0
                order = ("reference", "balanced") if ordinary_first else ("balanced", "reference")
                outcomes = {}
                scorer.cache.clear()
                for name in order:
                    use_prefix = name == "balanced"
                    engine.model.choose = scorer.choose if use_prefix else ordinary
                    engine.prefix_options = alternate_cache if use_prefix else ordinary_cache
                    output, info = engine.classify(product)
                    status, leaf = predicted(output)
                    outcome = {**row, "status": status, "prediction": leaf, "margin": info["margin"],
                               "candidates": info["candidates"], "seconds": info["seconds"]}
                    outcomes[name] = outcome
                    timing[name].append(outcome["seconds"])
                first, second = (outcomes[key] for key in ("reference", "balanced"))
                if first["candidates"] != second["candidates"]:
                    raise ValueError("The confirmation arms have a different catalog candidate set")
                policy = published_choice(first, second, controls["threshold"])
                outcomes["guarded"] = policy
                changes["suppressed_issues"] += policy is first
                changes["same_status_and_leaf"] += (first["status"], first["prediction"]) == (policy["status"], policy["prediction"])
                if row["expected"]:
                    correct_first = first["prediction"] == row["expected"]
                    correct_guard = policy["prediction"] == row["expected"]
                    changes["gained"] += correct_guard and not correct_first
                    changes["lost"] += correct_first and not correct_guard
                for name, outcome in outcomes.items():
                    count_outcome(quality[name], outcome)
                    count_outcome(panels[panel][name], outcome)
                timing["both_required_by_guard"].append(first["seconds"] + second["seconds"])
                used_groups.add(group)
                trace.write(json.dumps({"suite": panel, "id": row["id"], "group": group,
                     "expected": row["expected"], "validation_status": row["validation_status"],
                     "candidates": first["candidates"], "order": order,
                     "outcomes": {name: {k: value[k] for k in ("status", "prediction", "margin", "seconds")}
                                  for name, value in outcomes.items()}}) + "\n")
                if monotonic() - checkpoint >= 15:
                    checkpoint = monotonic()
                    trace.flush()
                    publish(f"Measured {quality['reference']['cases']} independent paired confirmations")
    before, after = (quality[name] for name in ("reference", "guarded"))
    result.update(status="measured", finished_at=now(), gates={
        "no_prior_exact_lost": changes["lost"] == 0,
        "minimum_exact_gain_met": after["correct"] >= before["correct"] + controls["minimum_exact_gain"],
        "no_more_wrong": after["wrong"] <= before["wrong"],
        "no_review_regression": after["control_review"] >= before["control_review"],
        "no_technical_errors": after["technical_errors"] == 0,
    })
    publish("Saved independent exact-match, abstention and technical gate results")


if __name__ == "__main__":
    main()
