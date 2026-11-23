"""Evaluate the trained package against byte-matched reference outputs on established DirtyInput."""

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
from position_balanced_benchmark_trial import EVIDENCE, OUTCOME, archive_rows, fingerprint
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
    controls = spec["learned_review_broad"]
    receipt_path = (TASK / controls["benchmark"]["path"]).resolve()
    if (not receipt_path.is_relative_to(TASK / "experiments/evaluations")
            or digest(receipt_path) != controls["benchmark"]["sha256"]):
        raise ValueError("The historical comparison receipt changed")
    benchmark = read_json(receipt_path)
    verified = session["rounds"][controls["fidelity_round"] - 1]
    descriptor = verified["candidate"]
    if (verified["status"] != "measured" or not verified.get("teacher_review")
            or descriptor != controls["candidate"] or not all(verified["gates"].values())
            or benchmark["challenger"]["manifest_sha256"] != spec["reference"]["manifest_sha256"]):
        raise ValueError("The broad comparison requires the independently verified candidate and baseline")
    bundle = (ROOT / descriptor["path"]).resolve()
    if (not bundle.is_relative_to(ROOT / ".artifacts/releases/product-classification")
            or digest(bundle / "manifest.json") != descriptor["manifest_sha256"]):
        raise ValueError("The learned runtime differs from the verified package")
    manifest = verify(bundle)
    if manifest["base_manifest_sha256"] != benchmark["challenger"]["manifest_sha256"]:
        raise ValueError("The replay baseline is different from the earlier paired model")

    before = {}
    for trace_file in benchmark["source_traces"].values():
        for row in archive_rows(trace_file, folder):
            if row["method"] != "challenger" or row["suite"] not in spec["panels"]:
                continue
            key = row["suite"], row["id"]
            last = before.setdefault(key, row)
            if fingerprint(last, EVIDENCE + OUTCOME) != fingerprint(row, EVIDENCE + OUTCOME):
                raise ValueError("Overlapping reference outputs differ")
    for panel, goal in spec["panels"].items():
        frozen = benchmark["panels"][panel]
        if goal["native_review"]["sha256"] != frozen["dataset_sha256"]:
            raise ValueError("The proposed source no longer matches the paired benchmark dataset")
    if len(before) < sum(panel["count"] for panel in spec["panels"].values()):
        raise ValueError("The verified reference is missing product pairs")

    namespace = "learned_review_broad_runtime"
    parse = reader(bundle, namespace)
    engine = import_module(f"{namespace}.classifier").Classifier(bundle, args.model_dir)
    engine.warm()
    if engine.model.device != benchmark["device"]:
        raise ValueError("The broad classification comparison uses a different model device")
    observed, changes = defaultdict(Counter), Counter()
    panels = defaultdict(lambda: defaultdict(Counter))
    routes = Counter()
    timings = defaultdict(list)
    groups = set()
    count = Counter()
    report = TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html"
    result = {"round": number, "hypothesis": spec["hypothesis"], "status": "running", "started_at": now(),
              "metrics": {}, "device": engine.model.device, "candidate": descriptor, "release_eligible": False}

    def publish(phase):
        result.update(phase=phase, updated_at=now(), learned_review_broad={
            "quality": observed, "panels": panels, "routes": routes, "changes": changes,
            "count": count, "groups": len(groups), "reference_is_archived": True,
            "median_seconds": {arm: median(values) for arm, values in timings.items()},
        })
        write_json(folder / f"result-{number:02}.json", result)
        page(report, session, result)

    publish("Comparing fresh packaged decisions with the verified historical reference")
    previous_tick = monotonic()
    with (folder / f"diagnostics-{number:02}.jsonl").open("x", encoding="utf-8") as trace:
        for panel, goal in spec["panels"].items():
            rows, products = load_panel(goal, spec["sample_seed"], parse, engine, manifest, folder)
            for row in rows:
                if monotonic() >= args.deadline - 22:
                    result["status"] = "partial"
                    publish("Saved all paired decisions completed before the review checkpoint")
                    return
                ordinary = before[panel, row["id"]]
                if fingerprint(row, EVIDENCE) != fingerprint(ordinary, EVIDENCE):
                    raise ValueError("The baseline prediction does not belong to this reviewed source evidence")
                product = products[row["id"]]
                classified, diagnostics = engine.classify(product)
                status, leaf = predicted(classified)
                classification = classified["Classification"][0]
                if (classified["ReleaseVersion"] != manifest["release_id"]
                        or classification["ModelVersion"] != manifest["review_adapter"]["model_version"]
                        or classified["ProductId"] != product.product_id or classified["Source"]["Locator"] != product.location
                        or leaf and (leaf not in engine.catalog.nodes or leaf not in diagnostics["candidates"])):
                    raise ValueError("Fresh standalone result does not match valid product and category identity")
                current = {**row, "status": status, "prediction": leaf, "candidates": diagnostics["candidates"],
                           "latency_seconds": diagnostics["seconds"]}
                for arm, pair in (("reference", ordinary), ("learned", current)):
                    count_outcome(observed[arm], pair)
                    count_outcome(panels[panel][arm], pair)
                    timings[arm].append(pair["latency_seconds"])
                if row["expected"]:
                    was = ordinary["prediction"] == row["expected"]
                    now_correct = leaf == row["expected"]
                    changes["exact_gained"] += now_correct and not was
                    changes["exact_lost"] += was and not now_correct
                count["paired"] += 1
                groups.add(row["group"])
                deployment = diagnostics.get("role_comparison", {})
                for key in ("accepted", "attempted", "unavailable", "explicit_review"):
                    routes[key] += deployment.get(key, False)
                trace.write(json.dumps({"suite": panel, "id": row["id"], **{key: row[key] for key in EVIDENCE},
                    "reference": {key: ordinary[key] for key in (*OUTCOME, "latency_seconds")},
                    "learned": {key: current[key] for key in (*OUTCOME, "latency_seconds")},
                    "comparison": deployment}) + "\n")
                if monotonic() - previous_tick >= 15:
                    previous_tick = monotonic()
                    trace.flush()
                    publish(f"Measured {count['paired']} matched product outcomes on the established cohort")
    result.update(status="measured", finished_at=now())
    publish("Saved complete matched quality and operational observations")


if __name__ == "__main__":
    main()
