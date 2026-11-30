"""Replay the selected preview on the widest bounded slice of protected Teacher evidence."""

import argparse
from collections import Counter, defaultdict, deque
from contextlib import ExitStack
from itertools import islice, zip_longest
import json
import os
from pathlib import Path
from random import Random
from statistics import mean
from time import monotonic

from baseline import summarize
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_catalog_coverage_inventory import source_rows
from hill_confidence_fit import rows
from hill_confidence_measure import load_reference
from hill_model import assert_inputs, bounded_stop
from hill_multiview_menus import candidate_menus
from hill_panels import menu_views
from hill_preview_acceleration import comparisons, macos_peak_memory
from hill_preview_device_compare import DevicePreview, require_device
from teacher import FOLDER, PROGRESS, TASK, update_current

from runtime.catalog import terms
from runtime.retrieval import evidence_terms
from runtime.role_retrieval import product_fields


def branch(row):
    return row["group"].split("/", 1)[0]


def breadth_order(cases, rng):
    """Round-robin branches and shapes with all first family occurrences before repeats."""
    branches = defaultdict(lambda: defaultdict(deque))
    shuffled = list(cases)
    rng.shuffle(shuffled)
    for row in shuffled:
        branches[branch(row)][row["fixture_language"], row["format"], row.get("source")].append(row)
    branch_orders = []
    for strata in branches.values():
        branch_orders.append([row for cycle in zip_longest(*strata.values()) for row in cycle if row is not None])
    first, repeats, seen = [], [], set()
    for cycle in zip_longest(*branch_orders):
        for row in cycle:
            if row is None:
                continue
            family = row["group"]
            (repeats if family in seen else first).append(row)
            seen.add(family)
    return [*first, *repeats]


def replay_order(corpus, config, previous=()):
    rng = Random(config["seed"])
    previous_ids = {row["id"] for row in previous}
    exact_groups = {row["group"] for row in previous if row["expected"]}
    control_groups = {row["group"] for row in previous if not row["expected"]}
    remaining = [row for row in corpus if row["id"] not in previous_ids]
    exact = breadth_order([row for row in remaining if row["expected"]], rng)
    exact.sort(key=lambda row: row["group"] in exact_groups)
    if language := config.get("prioritized_fixture_language"):
        exact = language_priority(exact, language)
    review_cases = breadth_order([row for row in remaining if not row["expected"]], rng)
    review_cases.sort(key=lambda row: row["group"] in control_groups)
    controls = iter(review_cases)
    for index, row in enumerate(exact, 1):
        yield row
        if index % config["exact_per_control"] == 0 and (control := next(controls, None)):
            yield control
    yield from controls


def language_priority(cases, language):
    """Allocate two exact cases to the undermeasured language for each other case."""
    prioritized = (row for row in cases if row["fixture_language"] == language)
    others = (row for row in cases if row["fixture_language"] != language)
    while batch := list(islice(prioritized, 2)):
        yield from batch
        yield from islice(others, 1)
    yield from others


def prior_decisions(config, indexed):
    """Reuse protected case decisions from the same preview and archive."""
    prior = {}
    backends = config.get("previous_replay_backends", [config["accelerator"]])
    for descriptor in config.get("previous_replays", ()):
        path = ROOT / descriptor["path"]
        if digest(path) != descriptor["sha256"]:
            raise ValueError("The scored archive receipt changed")
        receipt = read_json(path)
        for receipt_key, config_key in (("catalog", "catalog"), ("confidence_profile", "confidence_profile"),
                                        ("source_archive", "corpus")):
            if receipt[receipt_key] != config[config_key]:
                raise ValueError(f"The continuation changed {receipt_key}")
        backend = receipt["backend"]
        if backend not in backends:
            raise ValueError(f"Unregistered previous backend: {backend}")
        if "previous_replay_backends" in config:
            journal = read_json(TASK / "experiments/runs" / f"{path.stem}.json")
            for key in ("adapter", "rank_margins", "typed_choice_locale", "models", "current_catalog"):
                if journal.get(key) != config.get(key):
                    raise ValueError(f"Previous archive replay changed {key}: {path.stem}")
            profile = config["profile_descriptor"]
            if journal["inputs"].get(profile["path"]) != profile["sha256"]:
                raise ValueError(f"Previous archive replay used a different profile file: {path.stem}")
        for row in rows(receipt["accepted"]):
            original = indexed[row["id"]]
            if row["id"] in prior or any(row[key] != original[key] for key in ("expected", "group", "format")):
                raise ValueError("Previously scored decisions duplicate or change a frozen archive case")
            prior[row["id"]] = {**row, "replay_backend": backend}
    return list(prior.values())


def breadth_counts(current, previous):
    initial = {row["group"] for row in previous if row["expected"]}
    evaluated = {row["group"] for row in current if row["expected"]}
    initial_paths = {row["expected"] for row in previous if row["expected"]}
    evaluated_paths = {row["expected"] for row in current if row["expected"]}
    return {"prior_pairs": len(previous), "cumulative_pairs": len(previous) + len(current),
            "prior_exact_families": len(initial), "new_exact_families": len(evaluated - initial),
            "cumulative_exact_families": len(initial | evaluated),
            "new_exact_paths": len(evaluated_paths - initial_paths),
            "cumulative_exact_paths": len(initial_paths | evaluated_paths)}


def archive_index(corpus, descriptors):
    needed = defaultdict(dict)
    for row in corpus:
        needed[row["historical_trace"]][row["id"]] = row
    matched = {}
    for descriptor in descriptors:
        required = needed.pop(descriptor["path"], {})
        if not required:
            continue
        for observed in source_rows(descriptor):
            identity = observed["id"]
            if identity not in required:
                continue
            expected = required.pop(identity)
            if any(observed[key] != expected[key] for key in ("group", "format", "expected")):
                raise ValueError(f"Historical match changed case metadata: {identity}")
            matched[identity] = observed
        if required:
            raise ValueError(f"Historical trace is missing {len(required)} paired cases")
    if needed or len(matched) != len(corpus):
        raise ValueError("Some frozen cases cannot be joined to their archived decision")
    return matched


def current_menu(classifier, row):
    if row.get("reason") or not terms(row["evidence"]):
        return []
    views = menu_views(classifier.weighted, row, terms, evidence_terms)
    return candidate_menus(row, views, classifier.lexical, classifier.roles, product_fields)["fused_eight"]


def metrics(records):
    result = summarize(records)
    exact = [row for row in records if row["expected"]]
    groups = defaultdict(list)
    hierarchy = Counter()
    for row in exact:
        actual, expected = row["prediction"], row["expected"]
        groups[row["group"]].append(actual == expected)
        if actual:
            actual_parts, expected_parts = actual.split("/"), expected.split("/")
            for depth in range(1, 5):
                if actual_parts[:depth] == expected_parts[:depth]:
                    hierarchy[str(depth)] += 1
    correct = result.get("correct", 0)
    issued = correct + result.get("wrong", 0)
    return {**result, "eligible_issued": issued, "eligible_reviews": len(exact) - issued,
            "overall_exact": correct / len(exact) if exact else None,
            "issued_exact": correct / issued if issued else None,
            "eligible_coverage": issued / len(exact) if exact else None,
            "eligible_families": len(groups),
            "eligible_branches": len({branch(row) for row in exact}),
            "family_weighted_exact": mean(map(mean, groups.values())) if groups else None,
            "hierarchical_correct": {str(depth): hierarchy[str(depth)] for depth in range(1, 5)}}


def matched_metrics(new, old):
    before = [old[row["id"]] for row in new]
    changes = Counter()
    for previous, current in zip(before, new, strict=True):
        expected = current["expected"]
        changes["same_ordered_menu"] += previous["menu"] == current["menu"]
        changes["same_path_or_review"] += previous["prediction"] == current["prediction"]
        if expected:
            old_correct = previous["prediction"] == expected
            new_correct = current["prediction"] == expected
            changes["became_exact"] += new_correct and not old_correct
            changes["lost_exact"] += old_correct and not new_correct
        else:
            changes["review_recovered"] += bool(previous["prediction"]) and not current["prediction"]
            changes["review_lost"] += not previous["prediction"] and bool(current["prediction"])
    return {"historical": metrics(before), "current": metrics(new), "changes": dict(changes)}


def breakdown(records, old, cases):
    fields = {"branch": branch, "language": lambda row: row["fixture_language"],
              "format": lambda row: row["format"], "source": lambda row: row.get("source", "Unknown")}
    result = {}
    for name, identify in fields.items():
        groups = defaultdict(list)
        for record in records:
            groups[identify(cases[record["id"]])].append(record)
        result[name] = {key: matched_metrics(group, old) for key, group in sorted(groups.items())}
    return result


def replay_classifier(config, reference, device):
    if device == "f16-metal":
        from hill_gguf_metal_measure import MetalGGUFPreview

        return MetalGGUFPreview(reference, config, device), device, None

    import torch

    fallback_reason = None
    try:
        require_device(torch, device)
    except RuntimeError as error:
        fallback_reason = str(error)
        device = "cpu"
    return DevicePreview(reference, device), device, fallback_reason


def backend_bridge(classifier, config, previous, indexed, trace):
    if not config.get("bridge_cases"):
        return {}
    reference = {row["id"]: row for row in previous if row["replay_backend"] == "mps"}
    rng = Random(config["seed"])
    selected = []
    for expected, limit in config["bridge_cases"].items():
        cases = [indexed[row["id"]] for row in reference.values() if bool(row["expected"]) == (expected == "exact")]
        selected.extend(breadth_order(cases, rng)[:limit])
    measured = []
    for case in selected:
        row = classifier.measure({**case, "menu": current_menu(classifier, case)})
        trace.write(json.dumps({"scope": "backend-bridge", "result": row}, allow_nan=False) + "\n")
        measured.append(row)
    trace.flush()
    paired, examples = comparisons(measured, reference)
    return {"comparison": "mps -> f16-metal", "counts": paired, "examples": examples}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    config = read_json(parser.parse_args().config)
    started = monotonic()
    assert_inputs(config)
    progress = read_json(PROGRESS)
    stop = bounded_stop(started, config, progress, reserve=42)
    output = FOLDER / f"{config['id']}.json"
    checkpoint = output.with_name(output.stem + "-checkpoint.jsonl")
    partial = FOLDER / "replay-live.json"
    os.environ.setdefault("HF_MODULES_CACHE", str(ROOT / ".artifacts/ezbaseclassification/web-test/transformers-modules"))
    os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
    reference = load_reference("cpu")
    _, recipe, catalog, _, typed_locale, profile = reference
    if (catalog.version != config["catalog"] or not profile or profile.identifier != config["confidence_profile"]
            or recipe["checkpoint"] != config["adapter"] or recipe["rank_margins"] != config["rank_margins"]
            or typed_locale != config["typed_choice_locale"]):
        raise ValueError("The current preview differs from the preregistered recipe")
    corpus = rows(config["corpus"])
    indexed = {row["id"]: row for row in corpus}
    previous = prior_decisions(config, indexed)
    descriptors = read_json(ROOT / config["coverage_configuration"]["path"])["model_traces"]
    historical = archive_index(corpus, descriptors)
    historical_full = metrics(list(historical.values()))
    ordered = list(replay_order(corpus, config, previous))
    expected_count = len(corpus) - len(previous)
    if len(ordered) != expected_count or len({row["id"] for row in ordered}) != expected_count:
        raise ValueError("The frozen schedule must cover every remaining archive case exactly once")
    schedule = persist(output.with_name(output.stem + "-schedule.jsonl.gz"),
                       [{"id": row["id"], "group": row["group"], "expected": row["expected"]} for row in ordered])

    signed = read_json(ROOT / config["parity_receipt"]["path"])
    if signed["catalog"] != catalog.version or signed["confidence_profile"] != profile.identifier:
        raise ValueError("CPU parity receipt uses a different preview")
    signed_cases = {row["id"]: row for row in rows(signed["panel"])}
    cpu = {row["id"]: row for row in rows(signed["accepted"])}
    sentinels = [signed_cases[key] for key in config["parity_case_ids"]]
    if ({row["id"] for row in sentinels} & indexed.keys()
            or {row["evidence"] for row in sentinels} & {row["evidence"] for row in ordered}):
        raise ValueError("The signed parity and archival panels share a case or original product evidence")

    classifier, device, fallback_reason = replay_classifier(config, reference, config["accelerator"])
    if classifier.base_reference != progress["model"]:
        raise ValueError("The replay loaded a different pinned model reference")
    parity, parity_changes, bridge, decisions = {}, [], {}, []
    model_forwards = 0
    with ExitStack() as resources:
        classifier.warm()
        if device == "f16-metal":
            resources.callback(classifier.model.close)
        warm_seconds = monotonic() - started
        trace = resources.enter_context(checkpoint.open("x", encoding="utf-8"))
        if device != "cpu":
            paired = []
            for row in sentinels:
                observed = classifier.measure(row)
                paired.append(observed)
                trace.write(json.dumps({"scope": "signed-cpu-parity", "result": observed}, allow_nan=False) + "\n")
                trace.flush()
            parity, parity_changes = comparisons(paired, cpu)
            if device == "mps" and any(parity.get(f"changed_{key}") for key in ("status", "prediction", "reason")):
                fallback_reason = "Metal changed an outcome in the signed CPU parity panel."
                del classifier
                device = "cpu"
                classifier = DevicePreview(reference, device)
                classifier.warm()
        if device == "f16-metal":
            bridge = backend_bridge(classifier, config, previous, indexed, trace)
        replay_started = monotonic()
        next_snapshot = replay_started + 30
        next_dashboard = replay_started + 120
        update_current(phase="Replaying matched protected Teacher cases", device=device,
                       hill_metrics={"archive references": historical_full["eligible"], "parity pairs": parity.get("pairs", 0),
                                     **breadth_counts(decisions, previous)})
        for row in ordered:
            if monotonic() >= stop:
                break
            observed = classifier.measure({**row, "menu": current_menu(classifier, row)})
            if (observed["confidence"] is not None) != (observed["status"] == "classified"):
                raise ValueError("Preview returned confidence on the wrong decision status")
            predicted = observed["prediction"]
            if predicted is not None and (predicted not in catalog.nodes or predicted not in observed["menu"]):
                raise ValueError("Preview returned an invalid catalog path")
            decisions.append(observed)
            model_forwards += observed["reference_key"] is not None
            trace.write(json.dumps({"scope": "historical-replay", "result": observed}, allow_nan=False) + "\n")
            trace.flush()
            now = monotonic()
            if now >= next_snapshot:
                measured = matched_metrics(decisions, historical)
                breadth = breadth_counts(decisions, previous)
                elapsed = now - started
                write_json(partial, {"id": config["id"], "device": device, "seconds": elapsed, "pairs": len(decisions),
                                     "breadth": breadth,
                                     "pairs_per_minute": len(decisions) * 60 / elapsed,
                                     "matched": measured, "parity": parity, "fallback_reason": fallback_reason,
                                     "model_forwards": model_forwards})
                next_snapshot = now + 30
                if now >= next_dashboard:
                    current = measured["current"]
                    update_current(phase=f"Compared {len(decisions):,} cases with archived Teacher decisions", device=device,
                                   hill_metrics={"paired cases": len(decisions), "eligible families": current["eligible_families"],
                                                 "eligible branches": current["eligible_branches"],
                                                 "exact eligible paths": current.get("correct", 0),
                                                 "pairs per minute": round(len(decisions) * 60 / elapsed, 2), **breadth})
                    next_dashboard = now + 120
    elapsed = monotonic() - started
    result = {"catalog": catalog.version, "confidence_profile": profile.identifier, "backend": device,
              "scope": config["scope"], "source_archive": config["corpus"], "historical_full": historical_full,
              "schedule": schedule, "matched": matched_metrics(decisions, historical),
              "breakdowns": breakdown(decisions, historical, indexed), "parity": parity, "parity_changes": parity_changes,
              "backend_bridge": bridge,
              "fallback_reason": fallback_reason, "complete_archive": len(decisions) == len(ordered),
              "breadth": breadth_counts(decisions, previous),
              "pairs": len(decisions), "pairs_per_minute": len(decisions) * 60 / elapsed,
              "startup_seconds": warm_seconds, "replay_seconds": monotonic() - replay_started, "seconds": elapsed,
              "forward_seconds": sum(row["seconds"] for row in decisions), "model_forwards": model_forwards,
              "peak_rss_bytes_on_macos": macos_peak_memory(),
              "checkpoint": {"path": checkpoint.relative_to(ROOT).as_posix(), "sha256": digest(checkpoint)},
              "accepted": persist(output.with_suffix(".jsonl.gz"), decisions)}
    if previous and device == config["accelerator"]:
        combined = previous + decisions
        by_backend = defaultdict(list)
        for row in combined:
            by_backend[row.get("replay_backend", device)].append(row)
        result["cumulative"] = {"matched": matched_metrics(combined, historical),
                                "breakdowns": breakdown(combined, historical, indexed),
                                "by_backend": {name: matched_metrics(values, historical)
                                               for name, values in by_backend.items()}}
    write_json(output, result)
    update_current(phase=f"Archived {len(decisions):,} matched Teacher comparisons", device=device,
                   hill_metrics={"paired cases": len(decisions), "pairs per minute": round(result["pairs_per_minute"], 2),
                                 "eligible families": result["matched"]["current"]["eligible_families"],
                                 "eligible branches": result["matched"]["current"]["eligible_branches"], **result["breadth"]},
                   scores={"Matched protected archival replay": {"Historical policy": result["matched"]["historical"],
                                                                  "Current preview": result["matched"]["current"]}},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)})


if __name__ == "__main__":
    main()
