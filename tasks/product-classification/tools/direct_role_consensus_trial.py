"""Try a two-option comparison on independently supported role leads before the full role pass."""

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
from long_trial import TASK, page
from position_balanced_fidelity_trial import measured_rows
from source_route_replay_trial import count_outcome


def alternative_for(base, role, depth):
    """Use a different role lead only if the original retrieval independently ranked it near the top."""
    if base["model_seconds"] is None or base["status"] not in {"classified", "needs_review"}:
        return None
    lead = next(iter(role["candidates"]), None)
    if lead == base["prediction"] or lead not in base["candidates"][:depth]:
        return None
    rival = base["prediction"] or next((leaf for leaf in base["candidates"] if leaf != lead), None)
    return (rival, lead) if rival else None


def adjudicated(base, role, comparison):
    if comparison["position_scores"]:
        choice = comparison["position_scores"]["predictions"]["order_balanced"]
        if choice != base["prediction"] and choice == role["prediction"]:
            return role
    return base


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True, type=Path)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--deadline", required=True, type=float)
    args = parser.parse_args()
    spec = read_json(args.spec)
    folder, number = args.spec.parent, spec["round"]
    session = read_json(folder / "progress.json")
    controls = spec["direct_role_consensus"]
    parent = session["rounds"][controls["breadth_round"] - 1]
    comparator = session["rounds"][controls["comparator_round"] - 1]
    if (parent["diagnostics"]["sha256"] != controls["breadth_sha256"]
            or comparator["diagnostics"]["sha256"] != controls["comparator_sha256"]):
        raise ValueError("The approved baseline and comparison traces changed")
    parent_config, contrast_config = (
        read_json(TASK / "experiments/configs" / f"{spec['session']}-{index:02}.json")
        for index in (controls["breadth_round"], controls["comparator_round"])
    )
    if any(configuration[key] != spec[key] for configuration in (parent_config, contrast_config)
           for key in ("panels", "sample_seed", "models", "catalog_version")):
        raise ValueError("The compared policies must use identical product data and model references")
    base = measured_rows(folder, parent, "reference")
    role = measured_rows(folder, parent, "challenger")
    prior = measured_rows(folder, comparator)
    if base.keys() != role.keys() or base.keys() != prior.keys():
        raise ValueError("The recorded standard comparison must cover the same article keys")
    descriptor = controls["candidate"]
    bundle = (ROOT / descriptor["path"]).resolve()
    if (not bundle.is_relative_to(ROOT / ".artifacts/releases/product-classification")
            or digest(bundle / "manifest.json") != descriptor["manifest_sha256"]
            or descriptor["manifest_sha256"] != spec["reference"]["manifest_sha256"]):
        raise ValueError("The prototype uses a different sealed runtime")
    manifest = verify(bundle)
    if (manifest["base_manifest_sha256"] != parent["standalone_bundle"]["manifest_sha256"]
            or contrast_config["pair_adjudication"]["answer_prefix"] != "Selected option:"
            or contrast_config["pair_adjudication"]["prompt"]["sha256"] != controls["instructions_sha256"]):
        raise ValueError("The packaged comparator and prior matched scoring recipe differ")
    namespace = "agreed_role_top_candidate"
    parse = reader(bundle, namespace)
    engine = import_module(f"{namespace}.classifier").Classifier(bundle, args.model_dir)
    engine.warm()
    if engine.model.device != parent["device"]:
        raise ValueError("A different inference device would invalidate the matched comparison")
    decision = import_module(f"{namespace}.position_balanced")
    score = decision.answer_prefix_scorer(engine.model, "Selected option:")
    messages = import_module(f"{namespace}.semantic").messages
    instruction_path = bundle / "instructions/compare-two-options.md"
    if digest(instruction_path) != controls["instructions_sha256"]:
        raise ValueError("The role comparison instructions changed")
    instructions = instruction_path.read_text(encoding="utf-8")
    minimum = engine.config["minimum_model_margin"]
    timing = []
    quality = defaultdict(Counter)
    panels = defaultdict(lambda: defaultdict(Counter))
    counts, changes = Counter(), Counter()
    groups, families = set(), set()
    report = TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html"
    result = {"round": number, "hypothesis": spec["hypothesis"], "status": "running", "started_at": now(),
              "metrics": {}, "device": engine.model.device, "standalone_bundle": descriptor, "release_eligible": False}

    def publish(phase):
        result.update(phase=phase, updated_at=now(), direct_role_consensus={"counts": counts, "changes": changes,
                      "groups": len(groups), "catalog_families": len(families), "quality": quality, "panels": panels,
                      "median_pair_seconds": median(timing) if timing else None})
        write_json(folder / f"result-{number:02}.json", result)
        page(report, session, result)

    publish("Testing two-order comparisons only for independently supported role nominees")
    last = monotonic()
    with (folder / f"diagnostics-{number:02}.jsonl").open("x", encoding="utf-8") as trace:
        for suite, panel in spec["panels"].items():
            rows, products = load_panel(panel, spec["sample_seed"], parse, engine, manifest, folder)
            for row in rows:
                if monotonic() >= args.deadline - 20:
                    result["status"] = "partial"
                    publish("Saved complete reference-matched outcomes at the review boundary")
                    return
                key = suite, row["id"]
                originally, alternate, comparison = base[key], role[key], prior[key]
                for entry in (originally, alternate):
                    entry.setdefault("validation_status", row.get("validation_status"))
                if any((entry["expected"], entry["group"]) != (row["expected"], row["group"])
                       for entry in (originally, alternate, comparison)):
                    raise ValueError("The source evidence or evaluation grouping changed")
                before = adjudicated(originally, alternate, comparison)
                picked = originally
                scores = None
                product = products[row["id"]]
                counts["articles"] += 1
                counts["previous_compared_pairs"] += comparison["position_scores"] is not None
                groups.add(row["group"])
                if row["expected"]:
                    families.add(row["expected"].rsplit("/", 1)[0])
                accepted = False
                if choices := alternative_for(originally, alternate, controls["top_depth"]):
                    counts["new_compare_calls"] += 1
                    left, right = choices
                    if any(leaf not in engine.catalog.nodes or leaf.count("/") != 3 for leaf in choices):
                        raise ValueError("Only available official catalog entries may be nominated")
                    direct = row["expected"] == right
                    counts["exact_proposals"] += direct
                    counts["new_exact_proposals"] += direct and comparison["position_scores"] is None
                    if comparison["candidate_pair"] == list(choices) and comparison["position_scores"]:
                        observed = comparison["position_scores"]["observed"]
                        scores = [observed[name] for name in ("original", "alternative", "review")]
                    if scores is not None:
                        counts["reused_comparison_scores"] += 1
                    else:
                        first, one = score(messages(instructions, product.evidence, engine.catalog, choices), 2)
                        reverse, two = score(messages(instructions, product.evidence, engine.catalog, choices[::-1]), 2)
                        scores = decision.aligned_scores(first, reverse)
                        timing.append(one + two)
                        counts["fresh_comparisons"] += 1
                    still_original, replacement, review = scores
                    if replacement - max(still_original, review) >= minimum:
                        language = engine.catalog.language("nl-NL", right)
                        if language is not None:
                            output = engine.finish(product, "classified", detail=engine.catalog.result(right, language))
                            if output["ProductId"] != product.product_id or output["Source"]["Locator"] != product.location:
                                raise ValueError("The proposed role candidate changed input identity")
                            picked = {**originally, "status": "classified", "prediction": right}
                            accepted = True
                            counts["second_full_passes_avoided"] += 1
                fallback = picked if accepted else before
                for name, outcome in (("original", originally), ("scoped_reference", before),
                                      ("direct_only", picked), ("direct_first_with_fallback", fallback)):
                    count_outcome(quality[name], outcome)
                    count_outcome(panels[suite][name], outcome)
                if row["expected"]:
                    standard = before["prediction"] == row["expected"]
                    direct = fallback["prediction"] == row["expected"]
                    changes["exact_gained"] += direct and not standard
                    changes["exact_lost"] += standard and not direct
                trace.write(json.dumps({"suite": suite, "id": row["id"], "group": row["group"], "expected": row["expected"],
                    "validation_status": row.get("validation_status"), "choices": choices, "scores": scores,
                    "original": originally["prediction"], "reference": before["prediction"],
                    "prediction": fallback["prediction"], "status": fallback["status"],
                    "direct_accepted": accepted, "direct_only_prediction": picked["prediction"]}) + "\n")
                if monotonic() - last >= 15:
                    last = monotonic()
                    trace.flush()
                    publish(f"Measured {counts['new_compare_calls']} consensus nominees across {counts['articles']} articles")
    result.update(status="measured", finished_at=now())
    publish("Saved measured candidate quality, review and avoided full role scoring calls")


if __name__ == "__main__":
    main()
