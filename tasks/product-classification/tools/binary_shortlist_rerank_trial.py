"""Test full shortlist support scores against recorded semantic classifications."""

import argparse
from collections import Counter
from importlib import import_module
import json
from math import isfinite
from pathlib import Path
from statistics import median
from time import monotonic

from adapter_trials import load_adapter
from archive_trial import reader
from binary_options import BinaryOptions
from binary_support_trial import match_question
from breadth_trial import load_panel
from family_reserve_classification_trial import count
from framework.datasets.registry import read_jsonl
from framework.experiments.runner import now
from framework.methodology.state import ROOT, digest, identifier, read_json, write_json
from framework.release_management.releases import verify
from long_trial import TASK, page
from source_family_retrieval_trial import prior_traces


def saved_support(spec, archive, folder):
    number = spec.get("support_round")
    if number is None:
        return {}
    run = archive["rounds"][number - 1]
    old = read_json(TASK / "experiments/configs" / f"{identifier(spec['session'])}-{number:02}.json")
    chosen = spec["support_arm"]
    descriptor = old["support_adapter"] if chosen == "adapter" else old["comparison_adapters"][chosen]
    fingerprints = ("tools/binary_options.py", "tools/binary_support_trial.py", "tools/archive_trial.py",
                    "tools/golden_inputs.py", "tools/breadth_trial.py", "tools/native_review.py")
    if (run["status"] != "measured" or not run.get("teacher_review")
            or run["reference"] != spec["reference"] or old.get("proposal_selection") != "model_issued"
            or old.get("proposal_session", spec["session"]) != spec["session"]
            or old["proposal_round"] != spec["paired_run"] or old["panels"] != spec["panels"]
            or old["models"] != spec["models"] or descriptor != spec["support_adapter"]
            or any(spec["implementations"][name] != old["implementations"][name] for name in fingerprints)):
        raise ValueError("Earlier support scores have different inputs or adapter weights")
    trace = run["diagnostics"]
    path = (ROOT / trace["path"]).resolve()
    if not path.is_relative_to(folder.resolve()) or digest(path) != trace["sha256"]:
        raise ValueError("An earlier support score changed")
    rows = {(row["suite"], row["id"], row["proposed"]): row[f"binary_{chosen}"] for row in read_jsonl(path)}
    if len(rows) != run["paired_proposals"]:
        raise ValueError("Earlier support scoring did not cover its declared population")
    return rows


def selected_leaf(prior, scores, minimum, lead, allow_retry):
    if prior and scores[prior] >= minimum:
        return prior
    if allow_retry:
        ranked = sorted(scores, key=lambda path: (-scores[path], path))
        winner = ranked[0]
        if (scores[winner] >= minimum and
                (len(ranked) == 1 or scores[winner] - scores[ranked[1]] >= lead)):
            return winner
    return None


def validated_outcome(engine, module, product, prior, leaf):
    if prior["prediction"] == leaf:
        return prior
    locale = engine.catalog.language("nl-NL", leaf) if leaf else None
    suppressed = bool(leaf and module.footwear_host_in_title(product) and leaf.rsplit("/", 1)[0] in module.GEOMETRY)
    valid = leaf and locale and not suppressed
    status = "classified" if valid else "needs_review"
    details = engine.catalog.result(leaf, locale) if valid else None
    result = engine.finish(product, status, None if valid else "no_supported_candidate", details, "nl-NL")
    if (result["ProductId"], result["Source"]["Locator"]) != (product.product_id, product.location):
        raise ValueError("The experimental support policy changed article identity")
    return {**prior, "prediction": leaf if valid else None, "status": status}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    spec = read_json(args.spec)
    folder, number = args.spec.parent, spec["round"]
    archive = read_json(folder / "progress.json")
    report = TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html"
    minimum, lead = spec["minimum_support"], spec["rerank_lead"]
    if not isfinite(minimum) or not isfinite(lead) or lead <= 0:
        raise ValueError("Expected a finite support threshold and positive ambiguity margin")
    result = {"round": number, "hypothesis": spec["hypothesis"], "status": "running", "metrics": {},
              "started_at": now(), "panels": {}, "panel_scores": {}, "release_eligible": False}
    measurements = Counter()
    latency = []

    def publish(phase):
        result.update(phase=phase, updated_at=now(), shortlist_verification=measurements,
                      median_verification_seconds=median(latency) if latency else None)
        write_json(folder / f"result-{number:02}.json", result)
        page(report, archive, result)

    publish("Verifying previous matched outcomes and the support checkpoint")
    original = prior_traces(spec, archive, folder)
    scores_recorded = saved_support(spec, archive, folder)
    bundle = ROOT / ".artifacts/releases/product-classification" / identifier(spec["bundle"])
    manifest = verify(bundle)
    if digest(bundle / "manifest.json") != spec["reference"]["manifest_sha256"]:
        raise ValueError("The pinned classifier changed")
    package = "binary_shortlist_rerank_runtime"
    parse = reader(bundle, package)
    runtime = import_module(f"{package}.classifier")
    engine = runtime.Classifier(bundle, args.model_dir)
    engine.warm()
    model = engine.model
    model.model = load_adapter(ROOT, model.model, spec["support_adapter"])
    scorer = BinaryOptions(model, minimum)
    result["device"] = model.device
    valid_paths = set(engine.catalog.leaves)
    complete = True
    with (folder / f"diagnostics-{number:02}.jsonl").open("x", encoding="utf-8") as output:
        for suite, panel in spec["panels"].items():
            rows, products = load_panel(panel, spec["sample_seed"], parse, engine, manifest, folder)
            metadata = {"label": panel["label"], "target": len(rows), "paired": 0,
                        "groups": len({row["group"] for row in rows}),
                        "families": len({row["expected"].rsplit("/", 1)[0] for row in rows if row["expected"]}),
                        "evidence_kind": "native provisional" if panel.get("native_review") else panel["split"]}
            result["panels"][suite] = metadata
            stats = {arm: Counter() for arm in ("reference", "challenger", "veto_only", "rescue_only")}
            result["panel_scores"][suite] = stats
            for row in rows:
                if monotonic() >= args.deadline - 25:
                    complete = False
                    break
                identity = row["id"]
                product = products[identity]
                saved = original[suite, identity]
                if (row["expected"], row["group"], row.get("validation_status")) != (
                        saved["expected"], saved["group"], saved["validation_status"]):
                    raise ValueError("Replayed classification belongs to different article evidence")
                prior = {name: saved[name] for name in ("prediction", "status", "candidates", "model_seconds")}
                veto = refined = prior
                scores = {}
                elapsed = 0.0
                if saved["model_seconds"] is not None and prior["candidates"]:
                    paths = prior["candidates"]
                    if not set(paths) <= valid_paths or (prior["prediction"] and prior["prediction"] not in paths):
                        raise ValueError("The original shortlist contains an invalid choice")
                    measurements["scored_records"] += 1

                    def candidate_score(leaf):
                        nonlocal elapsed
                        key = (suite, identity, leaf)
                        if key in scores_recorded:
                            measurements["recorded_scores"] += 1
                            return scores_recorded[key]
                        question = match_question(product, engine.catalog, [leaf])
                        value, seconds = scorer.choose(question, 1)
                        elapsed += seconds
                        measurements["new_scores"] += 1
                        return value["A"]

                    issued = prior["prediction"]
                    if issued:
                        scores[issued] = candidate_score(issued)
                    if not issued or scores[issued] < minimum:
                        for leaf in paths:
                            if leaf not in scores:
                                scores[leaf] = candidate_score(leaf)
                    if not all(map(isfinite, scores.values())):
                        raise ValueError("The shortlist verifier returned a non-finite score")
                    veto = validated_outcome(engine, runtime, product, prior,
                                             selected_leaf(issued, scores, minimum, lead, allow_retry=False))
                    refined = validated_outcome(engine, runtime, product, prior,
                                                selected_leaf(issued, scores, minimum, lead, allow_retry=True))
                    latency.append(elapsed)
                rescue = prior if prior["status"] == "classified" else refined
                for arm, decision in (("reference", prior), ("challenger", refined),
                                      ("veto_only", veto), ("rescue_only", rescue)):
                    count(stats[arm], row, decision)
                metadata["paired"] += 1
                output.write(json.dumps({"suite": suite, "id": identity, "group": row["group"],
                                         "expected": row["expected"], "reference": prior, "challenger": refined,
                                         "veto_only": veto, "rescue_only": rescue, "scores": scores, "verification_model_seconds": elapsed,
                                         "validation_status": row.get("validation_status")}) + "\n")
                if metadata["paired"] % 4 == 0:
                    output.flush()
                    publish(f"Measured support ranking · {suite} · {metadata['paired']}/{len(rows)}")
            if not complete:
                break
    result.update(status="measured" if complete else "partial", finished_at=now())
    publish("Saved matched precision, exact coverage and review outcomes")


if __name__ == "__main__":
    main()
