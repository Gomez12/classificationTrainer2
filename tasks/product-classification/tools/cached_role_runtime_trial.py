"""Compare complete product outputs and wall time with the guarded decision cache."""

import argparse
from collections import Counter, defaultdict
from importlib import import_module
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
from statistics import median
import sys
from time import monotonic

from archive_trial import reader
from breadth_trial import load_panel
from framework.experiments.runner import now
from framework.methodology.state import ROOT, digest, read_json, write_json
from framework.release_management.releases import verify
from long_trial import TASK, page
from position_balanced_fidelity_trial import measured_rows
from title_trial import predicted


def load_local(namespace, name, source, implementations):
    file = TASK / source
    if digest(file) != implementations[source]:
        raise ValueError(f"The predeclared runtime experiment changed: {name}")
    import_spec = spec_from_file_location(f"{namespace}.{name}", file)
    module = module_from_spec(import_spec)
    sys.modules[import_spec.name] = module
    import_spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    spec = read_json(args.spec)
    folder, number = args.spec.parent, spec["round"]
    session = read_json(folder / "progress.json")
    controls = spec["cached_role_runtime"]
    proof = session["rounds"][controls["prefill_round"] - 1]
    prior = session["rounds"][controls["fidelity_round"] - 1]
    prior_rows = measured_rows(folder, prior)
    descriptor = proof["candidate"]
    if (proof["status"] != "measured" or not proof.get("teacher_review")
            or descriptor != prior["candidate"] or descriptor != controls["candidate"]):
        raise ValueError("The guarded cache must match its reviewed comparison evidence")
    bundle = (ROOT / descriptor["path"]).resolve()
    if (not bundle.is_relative_to(ROOT / ".artifacts/releases/product-classification")
            or digest(bundle / "manifest.json") != descriptor["manifest_sha256"]):
        raise ValueError("The benchmark runtime differs from the measured package")
    manifest = verify(bundle)
    namespace = "cached_role_runtime"
    parse = reader(bundle, namespace)
    engine = import_module(f"{namespace}.classifier").Classifier(bundle, args.model_dir)
    engine.warm()
    if proof["device"] != engine.model.device:
        raise ValueError("The guarded runtime must use the profiling device")
    local_files = spec["implementations"]
    load_local(namespace, "shared_choice_prefill", "tools/shared_choice_prefill.py", local_files)
    trial = load_local(namespace, "cached_role_comparison",
                       "experiments/candidates/role-comparison/cached_role_comparison.py", local_files)
    if trial.PRECISION_GUARD != controls["precision_guard"]:
        raise ValueError("The original numeric guard changed")
    comparators = {
        "plain": import_module(f"{namespace}.role_comparison").RoleComparison(engine),
        "guarded": trial.RoleComparison(engine),
    }
    counts, routes = Counter(), Counter()
    timing = defaultdict(list)
    result = {"round": number, "hypothesis": spec["hypothesis"], "status": "running",
              "started_at": now(), "metrics": {}, "device": engine.model.device,
              "candidate": descriptor, "release_eligible": False}
    report = TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html"

    def publish(phase):
        result.update(phase=phase, updated_at=now(), cached_runtime={
            "counts": counts, "routes": routes,
            "median_seconds": {name: median(values) for name, values in timing.items()},
            "total_seconds": {name: sum(values) for name, values in timing.items()},
        })
        write_json(folder / f"result-{number:02}.json", result)
        page(report, session, result)

    publish("Running the original and cache-enabled pipelines with alternating order")
    checkpoint = monotonic()
    with (folder / f"diagnostics-{number:02}.jsonl").open("x", encoding="utf-8") as trace:
        for panel, goal in spec["panels"].items():
            rows, products = load_panel(goal, spec["sample_seed"], parse, engine, manifest, folder)
            for row in rows:
                if monotonic() >= args.deadline - 20:
                    result["status"] = "partial"
                    publish("Saved fully observed classification pairs before the review boundary")
                    return
                key = panel, row["id"]
                archived = prior_rows[key]
                case, measurements = {}, {}
                order = ("guarded", "plain") if counts["pairs"] % 2 else ("plain", "guarded")
                for arm in order:
                    engine.role_comparison = comparators[arm]
                    case[arm], measurements[arm] = engine.classify(products[row["id"]])
                    timing[f"{arm}_all"].append(measurements[arm]["seconds"])
                stages = {arm: measurements[arm].get("role_comparison", {}) for arm in order}
                route = stages["guarded"].get("prefill", {}).get("route", "no_comparison")
                original = predicted(case["plain"])
                restored = predicted(case["guarded"])
                counts["pairs"] += 1
                counts["reproduced"] += original == (archived["status"], archived["actual"])
                counts["structured_matches"] += case["plain"] == case["guarded"]
                counts["status_leaf_matches"] += original == restored
                counts["unchanged_decisions"] += stages["plain"].get("accepted") == stages["guarded"].get("accepted")
                counts["fallbacks"] += route == "precision_fallback"
                counts["cache_unavailable"] += route == "cache_unavailable"
                counts["classified"] += restored[0] == "classified"
                routes[route] += 1
                for arm, state in stages.items():
                    if state.get("attempted"):
                        timing[f"{arm}_comparison"].append(state["pair_model_seconds"])
                        timing[f"{arm}_compared_article"].append(measurements[arm]["seconds"])
                trace.write(json.dumps({"suite": panel, "id": row["id"], "group": row["group"],
                    "archive_match": original == (archived["status"], archived["actual"]),
                    "status": restored[0], "leaf": restored[1], "structured_match": case["plain"] == case["guarded"],
                    "route": route, "order": order, "timing": {arm: measurements[arm]["seconds"] for arm in order},
                    "comparison_seconds": {arm: stages[arm].get("pair_model_seconds") for arm in order}}) + "\n")
                if monotonic() - checkpoint >= 15:
                    checkpoint = monotonic()
                    trace.flush()
                    publish(f"Measured {counts['pairs']} matched full-runtime outputs")
    result.update(status="measured", finished_at=now())
    publish("Saved the guarded cache output parity and observed end-to-end timing")


if __name__ == "__main__":
    main()
