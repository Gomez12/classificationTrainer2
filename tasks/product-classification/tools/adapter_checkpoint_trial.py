"""Compare sealed adapter checkpoints on identical unseen articles."""

import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
from datetime import datetime, timedelta, timezone
from importlib import import_module
from itertools import zip_longest
import json
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from statistics import fmean, median
import sys
from time import monotonic

from adapter_trials import load_adapter, verified_adapter_directory
from archive_trial import reader
from breadth_trial import load_panel, predict, recorded_predictions
from framework.datasets.registry import read_jsonl
from framework.experiments.runner import now
from framework.methodology.state import digest, identifier, read_json, write_json
from framework.release_management.releases import verify
from long_trial import ROOT, TASK, page
from role_expansion_search import ROLE_REPLACEMENT_MODE, RoleExpansionSearch
from title_trial import predicted, quality


METHODS = ("reference", "quarter_hour", "final_checkpoint")
RECIPE_METHODS = ("reference", "original_recipe", "withheld_recipe")


def geometry_projections(geometry):
    return {(kind, layer) for kind in ("attention_layers", "feed_forward_layers")
            for layer in geometry.get(kind, [])}


def matched_recipes(spec, session):
    requested = spec["recipe_training_runs"]
    checkpoints = spec["checkpoints"]
    by_rate = spec.get("compare_learning_rate", False)
    by_margin = spec.get("compare_target_gap", False)
    by_geometry = spec.get("compare_lora_geometry", False)
    by_withholding = spec.get("compare_distinct_withholding", False)
    by_roles = spec.get("compare_role_curriculum", False)
    by_continuation = spec.get("compare_optimizer_continuation", False)
    by_natural = spec.get("compare_reviewed_natural_curriculum", False)
    if sum((by_rate, by_margin, by_geometry, by_withholding, by_roles, by_continuation, by_natural)) > 1:
        raise ValueError("Isolate one training recipe change in a comparison")
    if by_natural:
        variants = ("synthetic_recipe", "reviewed_natural_recipe")
    elif by_continuation:
        variants = ("original_recipe", "continued_recipe")
    elif by_roles:
        variants = ("original_recipe", "role_recipe")
    elif by_geometry:
        variants = ("original_recipe", "wider_recipe")
    elif by_margin:
        variants = ("original_recipe", "margin_recipe")
    elif by_rate:
        variants = ("lower_rate", "higher_rate")
    else:
        variants = RECIPE_METHODS[1:]
    if set(requested) != set(variants) or set(checkpoints) != set(variants) or len(set(requested.values())) != 2:
        raise ValueError("Compare the two registered training recipes")
    if not by_continuation and len({checkpoints[name]["steps"] for name in variants}) != 1:
        raise ValueError("Recipe checkpoints must have the same optimizer update count")
    directories = {}
    by_run = {row["round"]: row for row in session["rounds"]}
    if by_rate or by_margin or by_geometry or by_withholding or by_roles or by_continuation or by_natural:
        settings = []
        for name in variants:
            config = TASK / "experiments/configs" / f"{identifier(spec['session'])}-{requested[name]:02}.json"
            settings.append(read_json(config)["training"])
        lower, higher = settings
        if not (by_roles or by_natural) and len({checkpoints[name]["dataset_sha256"] for name in variants}) != 1:
            raise ValueError("The training recipe comparison requires one audited dataset")
        if by_natural:
            natural_run = by_run[requested["reviewed_natural_recipe"]]
            local = (ROOT / natural_run["adapter"]["path"]).resolve().parents[1]
            dataset = local / Path(higher["dataset"]).name
            manifest = dataset.with_suffix(".manifest.json")
            changed = {"dataset", "sha256", "steps", "reviewed_natural_mix", "natural_every",
                       "inventory_round", "manifest_sha256"}
            if (not dataset.is_relative_to(ROOT / ".artifacts")
                    or digest(manifest) != higher["manifest_sha256"]
                    or digest(dataset) != higher["sha256"]
                    or read_json(manifest)["synthetic_parent"]["sha256"] != lower["sha256"]
                    or lower.get("reviewed_natural_mix") or higher.get("reviewed_natural_mix") is not True
                    or lower["deployment_search"] != "sealed_role" or higher.get("natural_every", 0) < 2
                    or {k: value for k, value in lower.items() if k not in changed}
                    != {k: value for k, value in higher.items() if k not in changed}):
                raise ValueError("The natural fit must use the matching original choice recipe and audited parent")
        if by_continuation:
            parent_run, continuation_run = (by_run[requested[name]] for name in variants)
            resume = higher.get("resume", {})
            changed = {"steps", "resume"}
            expected = {"adapter": parent_run["adapter"], "training_offset": parent_run["adapter"]["steps"],
                        "optimizer": "continue"}
            if (lower.get("resume") or resume != expected or continuation_run.get("resumed_from") != expected
                    or "training-state.pt" not in expected["adapter"]["files"]
                    or {k: value for k, value in lower.items() if k not in changed}
                    != {k: value for k, value in higher.items() if k not in changed}):
                raise ValueError("The later checkpoint must continue the exact reviewed training trajectory")
        if by_roles:
            shaped = TASK / "datasets/syntheticdata" / f"{identifier(Path(higher['dataset']).stem)}.jsonl"
            provenance = read_json(shaped.with_suffix(".manifest.json"))
            changed = {"dataset", "sha256", "steps", "role_contrast"}
            if (lower.get("role_contrast") or not higher.get("role_contrast")
                    or lower["sha256"] == higher["sha256"] or digest(shaped) != higher["sha256"]
                    or provenance["sha256"] != higher["sha256"]
                    or provenance["base_corpus"]["sha256"] != lower["sha256"]
                    or any(settings[name]["sha256"] != checkpoints[arm]["dataset_sha256"]
                           for name, arm in enumerate(variants))
                    or {k: value for k, value in lower.items() if k not in changed}
                    != {k: value for k, value in higher.items() if k not in changed}):
                raise ValueError("Compare the trained role curriculum to its audited parent and matching base recipe")
        if by_rate and (lower["learning_rate"] >= higher["learning_rate"]
                        or {**lower, "learning_rate": higher["learning_rate"]} != higher):
            raise ValueError("The learning-rate comparison requires otherwise identical training recipes")
        if by_margin:
            dropped = {"target_gap", "retain_fit_state"}
            original = {k: value for k, value in lower.items() if k not in dropped}
            new = {k: value for k, value in higher.items() if k not in dropped}
            if lower.get("target_gap") or not higher.get("target_gap") or original != new:
                raise ValueError("The target-gap comparison requires otherwise identical training recipes")
        if by_geometry:
            dropped = {"lora_geometry", "retain_fit_state"}
            original = {k: value for k, value in lower.items() if k not in dropped}
            wider = {k: value for k, value in higher.items() if k not in dropped}
            first = lower.get("lora_geometry", {"rank": 8, "attention_layers": [22]})
            second = higher.get("lora_geometry", first)
            if (original != wider or first["rank"] != second["rank"]
                    or not geometry_projections(first) < geometry_projections(second)):
                raise ValueError("Compare a strict extension of the LoRA projections at the same rank and recipe")
        if by_withholding:
            dropped = {"withhold_expected_every", "withhold_distinct", "retain_fit_state"}
            original = {k: value for k, value in lower.items() if k not in dropped}
            withheld = {k: value for k, value in higher.items() if k not in dropped}
            if (lower.get("withhold_expected_every") or higher.get("withhold_distinct") is not True
                    or higher.get("withhold_expected_every", 0) < 2 or original != withheld):
                raise ValueError("Distinct option withholding requires otherwise identical training recipes")
    for method in variants:
        run = by_run[requested[method]]
        descriptor = checkpoints[method]
        final = run["adapter"]
        directory = verified_adapter_directory(ROOT, descriptor)
        if (not run.get("teacher_review") or run["reference"] != spec["reference"]
                or descriptor["dataset_sha256"] != final["dataset_sha256"]
                or not 0 < descriptor["steps"] <= final["steps"]
                or directory.name != f"step-{descriptor['steps']:03}"
                or directory.parent != (ROOT / final["path"]).resolve().parent):
            raise ValueError("An adapter does not belong to its reviewed source training run")
        directories[method] = directory
    return ("reference", *variants), checkpoints, directories


def matched_checkpoints(spec, session):
    if "recipe_training_runs" in spec:
        return matched_recipes(spec, session)
    checkpoints = spec["checkpoints"]
    training = next(row for row in session["rounds"] if row["round"] == spec["training_run"])
    early, final = (checkpoints[name] for name in METHODS[1:])
    if (not training.get("teacher_review") or training["adapter"] != final
            or training["reference"] != spec["reference"]
            or early["dataset_sha256"] != final["dataset_sha256"]
            or not 0 < early["steps"] < final["steps"]):
        raise ValueError("Both measured checkpoints must belong to the reviewed training run")
    early_path = verified_adapter_directory(ROOT, early)
    final_path = verified_adapter_directory(ROOT, final)
    if early_path.parent != final_path.parent or early_path.name != f"step-{early['steps']:03}":
        raise ValueError("The earlier checkpoint must be a step on the final checkpoint trajectory")
    return METHODS, checkpoints, {"quarter_hour": early_path, "final_checkpoint": final_path}


def saved_checkpoint_arms(spec, session, checksum, device, checkpoints):
    if not (reuse := spec.get("checkpoint_reuse")):
        return {}
    number = reuse["round"]
    original = next(row for row in session["rounds"] if row["round"] == number)
    configuration = read_json(TASK / f"experiments/configs/{identifier(spec['session'])}-{number:02}.json")
    if (not original.get("teacher_review") or original["status"] != "measured" or number >= spec["round"]
            or original["standalone_bundle"]["manifest_sha256"] != checksum or original["device"] != device):
        raise ValueError("Checkpoint reuse requires a reviewed and matching runtime")
    for field in ("sample_seed", "python_hash_seed", "catalog_version", "models"):
        if configuration[field] != spec[field]:
            raise ValueError(f"The previous checkpoint comparison differs in {field}")
    source_panels = configuration["panels"]
    if (any(spec["panels"].get(name) != descriptor for name, descriptor in source_panels.items())
            or not reuse.get("allow_new_panels") and source_panels != spec["panels"]):
        raise ValueError("The previous checkpoint comparison has different evaluation panels")
    for name in ("tools/golden_inputs.py", "tools/native_review.py"):
        if configuration["implementations"][name] != spec["implementations"][name] or (
            digest(TASK / name) != spec["implementations"][name]
        ):
            raise ValueError("Checkpoint reuse requires identical parser sources")
    mapping = reuse["methods"]
    if (not mapping or len(set(mapping.values())) != len(mapping) or
            any(checkpoints.get(new) != original["checkpoints"].get(old) or
                (new == "reference") != (old == "reference")
                for new, old in mapping.items()) or
            not set(mapping) <= set(checkpoints) | {"reference"}):
        raise ValueError("A reused checkpoint differs from its original weight fingerprint")
    source = original["diagnostics"]
    path = (ROOT / source["path"]).resolve()
    if not path.is_relative_to(ROOT / ".artifacts") or (
        digest(path) != source["sha256"] or source["sha256"] != reuse["trace_sha256"]
    ):
        raise ValueError("The archived checkpoint decisions changed")
    by_panel = {}
    reverse = {value: key for key, value in mapping.items()}
    for row in read_jsonl(path):
        if row["method"] not in reverse:
            continue
        key = row["suite"], row["id"], reverse[row["method"]]
        if key in by_panel or row.get("recorded_reference") or row.get("recorded_checkpoint"):
            raise ValueError("Checkpoint reuse needs complete fresh source measurements")
        by_panel[key] = row
    if len(by_panel) != sum(panel["count"] for panel in source_panels.values()) * len(mapping):
        raise ValueError("The source comparison is missing product decisions")
    return by_panel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    spec = read_json(args.spec)
    folder = args.spec.parent
    number = spec["round"]
    session = read_json(folder / "progress.json")
    report = TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html"
    wall_deadline = datetime.fromisoformat(spec["wall_deadline"])
    methods, checkpoints, directories = matched_checkpoints(spec, session)
    current = {"round": number, "hypothesis": spec["hypothesis"], "status": "running", "started_at": now(),
               "metrics": {}, "panels": {}, "checkpoints": checkpoints}
    observations = defaultdict(lambda: defaultdict(list))
    groups = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    durations = defaultdict(lambda: defaultdict(list))
    calls = defaultdict(Counter)
    replays = defaultdict(Counter)
    last = 0.0

    def publish(phase, force=False):
        nonlocal last
        if not force and monotonic() - last < 10:
            return
        last = monotonic()
        scores = {}
        for panel in current["panels"]:
            scores[panel] = {}
            for method in methods:
                counts = quality(observations[panel][method])
                measured_groups = groups[panel][method].values()
                timings = durations[panel][method]
                scores[panel][method] = {
                    **counts,
                    "wrong_eligible": counts.get("eligible_classified", 0) - counts.get("correct", 0),
                    "group_weighted_exact": fmean(fmean(values) for values in measured_groups) if measured_groups else None,
                    "median_latency_seconds": median(timings) if timings else None,
                    "semantic_inferences": calls[panel][method], "reused_predictions": replays[panel][method],
                }
        current.update(phase=phase, updated_at=now(), checkpoint_scores=scores,
                       peak_process_rss_bytes=getrusage(RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024))
        write_json(folder / f"result-{number:02}.json", current)
        page(report, session, current)

    publish("Loading the original LFM3 model and both verified checkpoints", True)
    bundle = ROOT / ".artifacts/releases/product-classification" / identifier(spec["bundle"])
    manifest = verify(bundle)
    checksum = digest(bundle / "manifest.json")
    if checksum != spec["reference"]["manifest_sha256"]:
        raise ValueError("The standalone classifier differs from the training and baseline runtime")
    parse = reader(bundle, "checkpoint_trial_runtime")
    classifier = import_module("checkpoint_trial_runtime.classifier").Classifier(bundle, args.model_dir)
    classifier.warm()
    natural_pilot = spec.get("compare_reviewed_natural_curriculum", False)
    if natural_pilot:
        if not classifier.article_series_review or classifier.config["hybrid_limit"] != 8:
            raise ValueError("The natural pilot requires the fixed independent role shortlist")
        classifier.search = RoleExpansionSearch(classifier.catalog, classifier.search, ROLE_REPLACEMENT_MODE)
    model = classifier.model
    first, second = methods[1:]
    model.model = load_adapter(ROOT, model.model, checkpoints[first], first)
    model.model.load_adapter(directories[second], second, local_files_only=True, is_trainable=False)
    # Model states must never reuse a prefix calculated with different adapter weights.
    classifier.adapter = directories[first]
    current.update(device=model.device, standalone_bundle={"release_id": manifest["release_id"],
                   "path": bundle.relative_to(ROOT).as_posix(), "manifest_sha256": checksum})

    cached = recorded_predictions(spec, checksum, model.device)
    reused_checkpoints = saved_checkpoint_arms(spec, session, checksum, model.device, checkpoints)
    work = []
    for name, panel in spec["panels"].items():
        rows, products = load_panel(panel, spec["sample_seed"], parse, classifier, manifest, folder)
        if len(rows) != panel["count"]:
            raise ValueError("The evaluation panel is smaller than predeclared")
        current["panels"][name] = {"target": len(rows), "paired": 0, "label": panel["label"],
            "dataset_sha256": panel.get("native_review", panel)["sha256"],
            "evidence_kind": "native provisional" if "native_review" in panel else "Golden Synthetic development",
            "groups": len({row["group"] for row in rows}),
            "families": len({row["expected"].rsplit("/", 1)[0] for row in rows if row["expected"]}),
            "branches": len({row["expected"].split("/", 1)[0] for row in rows if row["expected"]}),
            "unresolved": sum(row.get("validation_status") == "unresolved" for row in rows)}
        work.append([(name, row, products[row["id"]]) for row in rows])

    complete = True
    with (folder / f"diagnostics-{number:02}.jsonl").open("x", encoding="utf-8") as output:
        for block in zip_longest(*work):
            if not complete:
                break
            for item in filter(None, block):
                if (monotonic() >= args.deadline - 17
                        or datetime.now(timezone.utc) >= wall_deadline - timedelta(seconds=17)):
                    complete = False
                    break
                panel, row, product = item
                expected = row["expected"]
                if expected and (expected not in classifier.catalog.nodes or expected.count("/") != 3):
                    raise ValueError("An expected label falls outside the pinned catalog")
                saved = cached.get(panel, {}).get(row["id"])
                observed = []
                for method in methods:
                    saved_checkpoint = reused_checkpoints.get((panel, row["id"], method))
                    prior = saved_checkpoint or (saved if method == "reference" else None)
                    if prior:
                        if (prior["expected"], prior["group"]) != (expected, row["group"]):
                            raise ValueError("The recorded label or group differs from the selected example")
                        status, leaf, candidates = prior["status"], prior["prediction"], prior["candidates"]
                        seconds = model_seconds = None
                        margin, reason = prior.get("margin"), prior.get("reason")
                        model_choice = prior.get("model_choice")
                        replays[panel][method] += 1
                    else:
                        context = model.model.disable_adapter() if method == "reference" else nullcontext()
                        if method != "reference":
                            model.model.set_adapter(method, inference_mode=True)
                        with context:
                            result, info = (predict(classifier, product, None) if natural_pilot
                                            else classifier.classify(product))
                        if (result["ProductId"], result["Source"]["Locator"]) != (product.product_id, product.location):
                            raise ValueError("The classifier changed the input product identity or locator")
                        status, leaf = predicted(result)
                        candidates, seconds = info["candidates"], info["seconds"]
                        model_seconds, margin = info["model_seconds"], info["margin"]
                        model_choice = info.get("model_choice")
                        reason = result["Classification"][0]["Reason"]
                        durations[panel][method].append(seconds)
                        calls[panel][method] += model_seconds is not None
                    if leaf and (leaf not in classifier.catalog.nodes or leaf not in candidates):
                        raise ValueError("A model selected an invalid or unoffered classification")
                    if observed and candidates != observed[0]["candidates"]:
                        raise ValueError("A checkpoint changed the fixed candidate list")
                    if row.get("validation_status") != "unresolved":
                        observations[panel][method].append((expected, leaf == expected, status, leaf, candidates))
                        if expected:
                            groups[panel][method][row["group"]].append(leaf == expected)
                    observed.append({"suite": panel, "id": row["id"], "group": row["group"], "method": method,
                                     "expected": expected, "prediction": leaf, "status": status,
                                     "candidates": candidates, "latency_seconds": seconds, "model_seconds": model_seconds,
                                     "model_choice": model_choice, "margin": margin, "reason": reason,
                                     "language": product.language,
                                     "validation_status": row.get("validation_status"),
                                     "recorded_reference": bool(method == "reference" and prior),
                                     "recorded_checkpoint": bool(saved_checkpoint and method != "reference")})
                for observation in observed:
                    output.write(json.dumps(observation, ensure_ascii=False) + "\n")
                current["panels"][panel]["paired"] += 1
            output.flush()
            completed = sum(panel["paired"] for panel in current["panels"].values())
            publish(f"Comparing the same {completed}/{sum(map(len, work))} articles across three model states")
    current.update(status="measured" if complete else "partial", finished_at=now())
    publish("Saved matched base and adapter checkpoint outputs", True)


if __name__ == "__main__":
    main()
