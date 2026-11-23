"""Reproduce the independently verified trained route in the sealed package and Pi host."""

import argparse
from collections import Counter
from importlib import import_module
import json
import os
from pathlib import Path
from statistics import median
from time import monotonic

from archive_trial import reader
from breadth_trial import load_panel
from framework.experiments.runner import now
from framework.methodology.state import ROOT, digest, identifier, read_json, write_json
from framework.release_management.releases import verify
from long_trial import TASK, page
from portable_release_trial import invoke
from position_balanced_fidelity_trial import measured_rows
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
    controls = spec["learned_review_fidelity"]
    recorded = session["rounds"][controls["runtime_round"] - 1]
    package = session["rounds"][controls["package_round"] - 1]
    if (not package.get("teacher_review") or package["status"] != "measured"
            or package["candidate"] != controls["candidate"] or recorded["diagnostics"]["sha256"] != controls["trace_sha256"]):
        raise ValueError("The independently tested experiment and candidate do not match")
    known = measured_rows(folder, recorded)
    config = read_json(TASK / "experiments/configs" /
                       f"{identifier(spec['session'])}-{controls['runtime_round']:02}.json")
    if config["panels"] != spec["panels"] or config["sample_seed"] != spec["sample_seed"]:
        raise ValueError("The runtime fidelity scope differs from the checked cohort")
    candidate = (ROOT / controls["candidate"]["path"]).resolve()
    if (not candidate.is_relative_to(ROOT / ".artifacts/releases/product-classification")
            or digest(candidate / "manifest.json") != controls["candidate"]["manifest_sha256"]):
        raise ValueError("The standalone learned review bundle changed")
    manifest = verify(candidate)
    if (manifest["evaluation"]["round"] != recorded["round"]
            or manifest["base_manifest_sha256"] != recorded["standalone_bundle"]["manifest_sha256"]):
        raise ValueError("The package was not registered for the observed prototype")
    prefix = "learned_review_packaged_fidelity"
    parse = reader(candidate, prefix)
    engine = import_module(f"{prefix}.classifier").Classifier(candidate, args.model_dir)
    engine.warm()
    if engine.model.device != recorded["device"]:
        raise ValueError("Fidelity requires the same model device as the recorded run")
    report = TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html"
    counts = Counter()
    latency = []
    result = {"round": number, "hypothesis": spec["hypothesis"], "status": "running", "started_at": now(),
              "metrics": {}, "device": engine.model.device, "candidate": controls["candidate"], "release_eligible": False}

    def publish(phase):
        result.update(phase=phase, updated_at=now(), learned_review_fidelity={
            "counts": counts, "median_seconds": median(latency) if latency else None,
        })
        write_json(folder / f"result-{number:02}.json", result)
        page(report, session, result)

    publish("Comparing sealed outputs with every independently observed prototype decision")
    checkpoint = monotonic()
    with (folder / f"diagnostics-{number:02}.jsonl").open("x", encoding="utf-8") as trace:
        for panel, selection in spec["panels"].items():
            rows, products = load_panel(selection, spec["sample_seed"], parse, engine, manifest, folder)
            for row in rows:
                if monotonic() >= args.deadline - 30:
                    result["status"] = "partial"
                    publish("Saved complete model and catalog fidelity records at the review boundary")
                    return
                observed = known.pop((panel, row["id"]))
                if (observed["group"], observed["expected"]) != (row["group"], row["expected"]):
                    raise ValueError("The confirmed product group or label changed")
                product = products[row["id"]]
                classified, info = engine.classify(product)
                status, leaf = predicted(classified)
                selected = classified["Classification"][0]
                if (classified["ReleaseVersion"] != manifest["release_id"]
                        or selected["ModelVersion"] != manifest["review_adapter"]["model_version"]
                        or selected["ClassificationVersion"] != manifest["catalog"]["version"]
                        or classified["ProductId"] != product.product_id
                        or classified["Source"]["Locator"] != product.location
                        or leaf and (leaf not in info["candidates"] or leaf not in engine.catalog.nodes)):
                    raise ValueError("The packaged result changed the input, model identity, or official category contract")
                prototype = observed["arms"]["learned"]
                previous = observed["arms"]["reference"]
                matches = (status, leaf) == (prototype["status"], prototype["prediction"])
                withdrawn = info.get("role_comparison", {}).get("explicit_review", False)
                expected_withdrawal = prototype["comparison"].get("explicit_review", False)
                counts["pairs"] += 1
                counts["matches"] += matches
                counts["same_review_action"] += withdrawn == expected_withdrawal
                counts["withdrawn"] += withdrawn
                counts["unavailable"] += info.get("role_comparison", {}).get("unavailable", False)
                counts["confirmed_changes"] += matches and (status, leaf) != (previous["status"], previous["prediction"])
                latency.append(info["seconds"])
                trace.write(json.dumps({"suite": panel, "id": row["id"], "group": row["group"],
                    "prototype": prototype["prediction"], "actual": leaf, "status": status, "matches": matches}) + "\n")
                if monotonic() - checkpoint >= 15:
                    checkpoint = monotonic()
                    trace.flush()
                    publish(f"Checked {counts['pairs']} standalone outputs against the frozen prototype")
    if known:
        raise ValueError("Packaged fidelity omitted registered source products")
    if pi := controls.get("pi"):
        executable = (ROOT / pi["path"]).resolve()
        if not executable.is_relative_to(ROOT / ".artifacts/pi") or digest(executable) != pi["sha256"]:
            raise ValueError("The locally installed offline Pi executable changed")
        publish("Checking file and inline product submissions in the offline Pi interface")
        environment = {name: value for name, value in os.environ.items() if name != "PYTHONPATH"}
        environment.update(AGENTTRAINED_BUNDLE=str(candidate), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        completed = invoke(candidate, [str(TASK / "tools/test_pi.py"), "--pi", str(executable),
                            "--model-dir", str(args.model_dir), "--expect-release", manifest["release_id"]],
                           args.deadline, environment)
        result["pi"] = json.loads(completed.stdout)
    result.update(status="measured", finished_at=now(), gates={
        "all_status_leaf_match": counts["matches"] == counts["pairs"],
        "all_review_actions_match": counts["same_review_action"] == counts["pairs"],
        "no_comparison_unavailable": not counts["unavailable"],
    })
    publish("Saved standalone prototype parity and offline host integration")


if __name__ == "__main__":
    main()
