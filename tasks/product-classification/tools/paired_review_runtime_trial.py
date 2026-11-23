"""Compare the complete guarded classifier and the separately fitted review prototype."""

import argparse
from collections import Counter, defaultdict
from importlib import import_module
import json
from pathlib import Path
from statistics import median
from time import monotonic

from adapter_trials import load_adapter
from archive_trial import reader
from breadth_trial import load_panel
from cached_role_runtime_trial import load_local
from framework.experiments.runner import now
from framework.methodology.state import ROOT, digest, read_json, write_json
from framework.release_management.releases import verify
from long_trial import TASK, page
from position_balanced_benchmark_trial import archive_rows
from position_balanced_fidelity_trial import measured_rows
from source_route_replay_trial import count_outcome
from title_trial import predicted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True, type=Path)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--deadline", required=True, type=float)
    args = parser.parse_args()
    spec = read_json(args.spec)
    folder, number = args.spec.parent, spec["round"]
    session = read_json(folder / "progress.json")
    controls = spec["paired_review_runtime"]
    fit = session["rounds"][controls["fit_round"] - 1]
    replay = session["rounds"][controls["review_replay_round"] - 1]
    if (not fit.get("teacher_review") or fit["status"] != "measured" or fit["adapter"] != controls["checkpoint"]
            or not replay.get("teacher_review") or replay["status"] != "measured"
            or replay["paired_review_replay"]["threshold"] != controls["threshold"]):
        raise ValueError("Expected the reviewed fitted model and current review experiment")
    blocked = {row["group"] for prior in controls["exclude_replay_rounds"]
               for row in measured_rows(folder, session["rounds"][prior - 1]).values()}
    factory = controls.get("policy", "learned")
    if factory == "review_veto":
        for index in controls["exclude_benchmark_rounds"]:
            trace = session["rounds"][index - 1]
            if trace["status"] != "measured" or not trace.get("teacher_review"):
                raise ValueError("Review the benchmark before independent validation")
            blocked.update(row["group"] for row in archive_rows(trace["diagnostics"], folder))
    bundle = (ROOT / fit["candidate"]["path"]).resolve()
    if (not bundle.is_relative_to(ROOT / ".artifacts/releases/product-classification")
            or digest(bundle / "manifest.json") != spec["reference"]["manifest_sha256"]):
        raise ValueError("The experiment baseline bundle changed")
    manifest = verify(bundle)
    namespace = "learned_pair_review_runtime"
    parse = reader(bundle, namespace)
    engine = import_module(f"{namespace}.classifier").Classifier(bundle, args.model_dir)
    engine.warm()
    if engine.config["minimum_model_margin"] != controls["threshold"] or engine.model.device != fit["device"]:
        raise ValueError("The frozen model score margin or hardware changed")
    model = engine.model
    model.model = load_adapter(ROOT, model.model, controls["checkpoint"])
    settings = spec["implementations"]
    learned = load_local(namespace, "learned_review",
                         "experiments/candidates/role-comparison/learned_review.py", settings)
    if factory == "review_veto":
        veto = load_local(namespace, "review_veto",
                          "experiments/candidates/role-comparison/review_veto.py", settings)
        candidate = veto.ReviewVetoRuntime(engine)
    elif factory == "learned":
        candidate = learned.LearnedReviewRuntime(engine)
    else:
        raise ValueError("Unknown paired review policy")
    proof = defaultdict(lambda: defaultdict(Counter))
    routes = defaultdict(Counter)
    groups = defaultdict(set)
    panels = defaultdict(lambda: defaultdict(Counter))
    timing = defaultdict(list)
    before_after = Counter()
    count = Counter()
    report = TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html"
    result = {"round": number, "hypothesis": spec["hypothesis"], "status": "running", "started_at": now(),
              "metrics": {}, "device": model.device, "standalone_bundle": fit["candidate"], "release_eligible": False}

    def publish(phase):
        result.update(phase=phase, updated_at=now(), learned_review_runtime={
            "scope": proof, "counts": count, "routes": routes, "panels": panels, "changes": before_after,
            "groups": {scope: len(entries) for scope, entries in groups.items()},
            "median_seconds": {name: median(values) for name, values in timing.items()},
        })
        write_json(folder / f"result-{number:02}.json", result)
        page(report, session, result)

    publish("Measuring complete original and learned review pipelines on reserved product groups")
    checkpoint = monotonic()
    with (folder / f"diagnostics-{number:02}.jsonl").open("x", encoding="utf-8") as output:
        for panel, selection in spec["panels"].items():
            rows, products = load_panel(selection, spec["sample_seed"], parse, engine, manifest, folder)
            scope = "native" if "native_review" in selection else "golden_synthetic"
            for row in rows:
                if monotonic() >= args.deadline - 20:
                    result["status"] = "partial"
                    publish("Saved all complete matched classifications at the review boundary")
                    return
                product = products[row["id"]]
                if row["group"] in blocked:
                    raise ValueError("Independent evaluation overlaps an input group used to select the gate")
                original_first = count["paired"] % 2 == 0
                order = ("reference", "learned") if original_first else ("learned", "reference")
                paired = {}
                for arm in order:
                    if arm == "reference":
                        with model.model.disable_adapter():
                            result_json, info = engine.classify(product)
                    else:
                        result_json, info = candidate.classify(product)
                    status, leaf = predicted(result_json)
                    if (result_json["ProductId"] != product.product_id or result_json["Source"]["Locator"] != product.location
                            or leaf and (leaf not in info["candidates"] or leaf not in engine.catalog.nodes)):
                        raise ValueError("The learned comparison changed input identity or issued a disallowed leaf")
                    outcome = {**row, "status": status, "prediction": leaf, "candidates": info["candidates"]}
                    outcome.setdefault("validation_status", None)
                    count_outcome(proof[scope][arm], outcome)
                    count_outcome(panels[panel][arm], outcome)
                    paired[arm] = {"status": status, "prediction": leaf, "seconds": info["seconds"],
                                   "comparison": info.get("role_comparison", {})}
                    for decision in ("attempted", "accepted", "explicit_review", "unavailable", "veto_checked"):
                        routes[arm][decision] += paired[arm]["comparison"].get(decision, False)
                    timing[arm].append(info["seconds"])
                reference, learned_outcome = (paired[arm] for arm in ("reference", "learned"))
                if row["expected"]:
                    before = reference["prediction"] == row["expected"]
                    after = learned_outcome["prediction"] == row["expected"]
                    before_after[f"{scope}_gained"] += after and not before
                    before_after[f"{scope}_lost"] += before and not after
                count["paired"] += 1
                groups[scope].add(row["group"])
                output.write(json.dumps({"suite": panel, "id": row["id"], "group": row["group"],
                  "expected": row["expected"], "validation_status": row.get("validation_status"), "arms": paired}) + "\n")
                if monotonic() - checkpoint >= 15:
                    checkpoint = monotonic()
                    output.flush()
                    publish(f"Measured {count['paired']} checked full-product pairs")
    result.update(status="measured", finished_at=now(), gates={
        "no_exact_regression": all(arms["learned"]["correct"] >= arms["reference"]["correct"] for arms in proof.values()),
        "no_wrong_increase": all(arms["learned"]["wrong"] <= arms["reference"]["wrong"] for arms in proof.values()),
        "no_review_regression": all(arms["learned"]["control_review"] >= arms["reference"]["control_review"]
                                    for arms in proof.values()),
        "no_technical_errors": all(not arms["learned"]["technical_errors"] for arms in proof.values()),
        "no_unavailable_comparison": not routes["learned"]["unavailable"],
    })
    publish("Saved complete independent paired outcomes and the frozen behavior gates")


if __name__ == "__main__":
    main()
