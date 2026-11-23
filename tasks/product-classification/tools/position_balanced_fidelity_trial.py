"""Verify the sealed full runtime reproduces the frozen confirmation decisions."""

import argparse
from collections import Counter, defaultdict
from importlib import import_module
import json
from pathlib import Path
from statistics import median
from time import monotonic

from archive_trial import reader
from breadth_trial import load_panel
from framework.datasets.registry import read_jsonl
from framework.experiments.runner import now
from framework.methodology.state import ROOT, digest, identifier, read_json, write_json
from framework.release_management.releases import verify
from long_trial import TASK, page
from source_route_replay_trial import count_outcome
from title_trial import predicted


def measured_rows(folder, source, arm=None):
    if source["status"] != "measured" or not source.get("teacher_review"):
        raise ValueError("Standalone matching requires a completed Teacher review of every source trace")
    descriptor = source["diagnostics"]
    path = (ROOT / descriptor["path"]).resolve()
    if not path.is_relative_to(folder.resolve()) or digest(path) != descriptor["sha256"]:
        raise ValueError("The observed source decisions changed")
    rows = {}
    for row in read_jsonl(path):
        if arm is not None and row.get("method") != arm:
            continue
        key = row["suite"], row["id"]
        if key in rows:
            raise ValueError("Repeated input in a frozen confirmation trace")
        rows[key] = row
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    spec = read_json(args.spec)
    folder, number = args.spec.parent, spec["round"]
    session = read_json(folder / "progress.json")
    controls = spec["position_balanced_fidelity"]
    reference = session["rounds"][controls["reference_round"] - 1]
    comparison = session["rounds"][controls["confirmation_round"] - 1]
    package = session["rounds"][controls["package_round"] - 1]
    original = measured_rows(folder, reference, "reference")
    expected = measured_rows(folder, comparison)
    if original.keys() != expected.keys() or not package.get("teacher_review") or package["status"] != "measured":
        raise ValueError("The compared outputs and candidate must match the reviewed release evidence")
    descriptor = package["candidate"]
    bundle = (ROOT / descriptor["path"]).resolve()
    if (not bundle.is_relative_to(ROOT / ".artifacts/releases/product-classification")
            or descriptor != controls["candidate"] or digest(bundle / "manifest.json") != descriptor["manifest_sha256"]):
        raise ValueError("The reviewed candidate bundle changed")
    manifest = verify(bundle)
    configuration = TASK / "experiments/configs" / f"{identifier(spec['session'])}-{reference['round']:02}.json"
    declaration = read_json(configuration)
    if (declaration["panels"] != spec["panels"] or declaration["sample_seed"] != spec["sample_seed"]
            or manifest["base_manifest_sha256"] != reference["standalone_bundle"]["manifest_sha256"]
            or manifest["evaluation"]["round"] != comparison["round"]):
        raise ValueError("The candidate was not sealed against this exact reference and confirmation")
    prefix = "position_balanced_fidelity_runtime"
    parse = reader(bundle, prefix)
    engine = import_module(f"{prefix}.classifier").Classifier(bundle, args.model_dir)
    engine.warm()
    if engine.model.device != reference["device"]:
        raise ValueError("The restored candidate is using a different inference device")
    report = TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html"
    counts = defaultdict(lambda: defaultdict(Counter))
    timing = defaultdict(list)
    fidelity = Counter()
    result = {"round": number, "hypothesis": spec["hypothesis"], "status": "running", "metrics": {},
              "started_at": now(), "device": engine.model.device, "candidate": descriptor, "release_eligible": False}

    def publish(phase):
        result.update(updated_at=now(), phase=phase, fidelity={"counts": fidelity, "quality": counts,
                    "median_seconds": {name: median(values) if values else None for name, values in timing.items()}})
        write_json(folder / f"result-{number:02}.json", result)
        page(report, session, result)

    publish("Evaluating the real packaged pipeline against frozen staged decisions")
    checkpoint = monotonic()
    with (folder / f"diagnostics-{number:02}.jsonl").open("x", encoding="utf-8") as output:
        for panel, selection in spec["panels"].items():
            rows, products = load_panel(selection, spec["sample_seed"], parse, engine, manifest, folder)
            scope = "native" if "native_review" in selection else "synthetic"
            for row in rows:
                if monotonic() >= args.deadline - 18:
                    result["status"] = "partial"
                    publish("Saved matched release results at the session review boundary")
                    return
                key = panel, row["id"]
                base, staged = original.pop(key), expected.pop(key)
                if any((row["expected"], row["group"]) != (prior["expected"], prior["group"])
                       for prior in (base, staged)):
                    raise ValueError("The restored product differs from its original review group")
                if scores := staged["position_scores"]:
                    reference_leaf = scores["predictions"]["order_balanced"]
                else:
                    reference_leaf = base["prediction"]
                reference_status = "classified" if reference_leaf else base["status"]
                product = products[row["id"]]
                classified, diagnostics = engine.classify(product)
                status, actual = predicted(classified)
                if ((classified["ProductId"], classified["Source"]["Locator"])
                        != (product.product_id, product.location) or classified["ReleaseVersion"] != manifest["release_id"]
                        or actual and (actual not in engine.catalog.nodes or actual not in diagnostics["candidates"])):
                    raise ValueError("The independently bundled classifier changed the input or catalog contract")
                compare = diagnostics.get("role_comparison", {})
                fidelity["cases"] += 1
                fidelity["status_and_leaf_match"] += (status, actual) == (reference_status, reference_leaf)
                fidelity["confirmed_changes"] += actual != base["prediction"] and actual == reference_leaf
                fidelity["runtime_replacements"] += compare.get("accepted", False)
                fidelity["comparison_unavailable"] += compare.get("unavailable", False)
                fidelity["adjudications"] += compare.get("attempted", False)
                timing["candidate"].append(diagnostics["seconds"])
                if base["latency_seconds"] is not None:
                    timing["reference"].append(base["latency_seconds"])
                candidate_outcome = {**base, "status": status, "prediction": actual, "candidates": diagnostics["candidates"]}
                count_outcome(counts[scope]["reference"], base)
                count_outcome(counts[scope]["candidate"], candidate_outcome)
                output.write(json.dumps({"suite": panel, "id": row["id"], "group": row["group"], "expected": row["expected"],
                    "original": base["prediction"], "staged": reference_leaf, "actual": actual,
                    "staged_status": reference_status, "status": status, "role_comparison": compare}) + "\n")
                if monotonic() - checkpoint >= 15:
                    checkpoint = monotonic()
                    output.flush()
                    publish(f"Verified {fidelity['cases']} packaged results from the frozen cohorts")
    if original or expected:
        raise ValueError("The packaged classifier evaluation omitted reviewed products")
    result.update(status="measured", finished_at=now())
    publish("Saved full paired package parity, quality and observed runtime")


if __name__ == "__main__":
    main()
