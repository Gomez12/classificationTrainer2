"""Check a sealed review gate against the existing matched native articles."""

import argparse
from collections import Counter
from datetime import datetime, timedelta, timezone
from importlib import import_module
import json
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
import sys
from time import monotonic

from archive_trial import reader
from breadth_trial import load_panel, sealed_challenger
from framework.experiments.runner import now
from framework.methodology.state import ROOT, digest, identifier, read_json, write_json
from framework.release_management.releases import verify
from long_trial import TASK, page


def recorded_cases(receipt):
    observed = {}
    for trace in receipt["diagnostics_by_run"].values():
        path = (ROOT / trace["path"]).resolve()
        if not path.is_relative_to(ROOT / ".artifacts") or digest(path) != trace["sha256"]:
            raise ValueError("The published matched diagnostic trace changed")
        with path.open(encoding="utf-8") as stream:
            for row in map(json.loads, stream):
                if row["method"] != "challenger" or row["suite"] not in receipt["panels"]:
                    continue
                key = row["suite"], row["id"]
                if key in observed or row["recorded_reference"]:
                    raise ValueError("Expected one fresh verified original decision per case")
                observed[key] = row
    if len(observed) != receipt["totals"]["challenger"]["records"]:
        raise ValueError("The broad recorded cohort size changed")
    return observed


def checked_receipt(source):
    path = (TASK / source["path"]).resolve()
    if not path.is_relative_to(TASK / "experiments/evaluations") or digest(path) != source["sha256"]:
        raise ValueError("The specified broad comparison changed")
    return read_json(path)


def original_hardware_receipt(spec, current):
    original = checked_receipt(spec["original_matched_receipt"])
    scope = current["scope_audit"]
    if (current["previous_comparison"] != spec["original_matched_receipt"]["path"]
            or original["diagnostics_by_run"] != current["original_diagnostics"]
            or original["challenger"] != current["reference"]
            or original["panels"] != current["panels"]
            or scope["guard_applies"] != 0 or scope["articles"] != original["totals"]["challenger"]["records"]):
        raise ValueError("The original outcomes cannot be transferred through the reviewed compatibility gate")
    return original


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    spec = read_json(args.spec)
    folder = args.spec.parent
    archive = read_json(folder / "progress.json")
    report = TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html"
    deadline = datetime.fromisoformat(spec["wall_deadline"]) - timedelta(seconds=12)
    summary = Counter()
    outcome = {"round": spec["round"], "status": "running", "started_at": now(),
               "hypothesis": spec["hypothesis"], "device": "cpu", "metrics": {},
               "guard_scope": summary, "native_panels": {},
               "method": "Exact package-path audit using prior matched predictions. No fresh semantic inference."}

    def publish(phase):
        outcome.update(phase=phase, updated_at=now(),
                       peak_process_rss_bytes=getrusage(RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024))
        write_json(folder / f"result-{spec['round']:02}.json", outcome)
        page(report, archive, outcome)

    hardware = bool(spec.get("verify_certified_hardware_package"))
    publish("Reconstructing the verified native cohort and both sealed runtime paths")
    receipt = checked_receipt(spec["matched_receipt"])
    if set(spec["panels"]) != set(receipt["panels"]):
        raise ValueError("Expected exactly the published native panels")
    original = original_hardware_receipt(spec, receipt) if hardware else receipt
    observed = recorded_cases(original)
    base = ROOT / ".artifacts/releases/product-classification" / identifier(spec["bundle"])
    manifest = verify(base)
    fingerprint = digest(base / "manifest.json")
    if fingerprint != receipt["challenger"]["manifest_sha256"] or fingerprint != spec["reference"]["manifest_sha256"]:
        raise ValueError("The input comparison must describe the package used as reference")
    runtime = "compatibility_scope_runtime"
    read_file = reader(base, runtime)
    classifier = import_module(f"{runtime}.classifier").Classifier(base, args.model_dir)
    candidate, descriptor = sealed_challenger(spec, base, classifier, args.model_dir)
    if candidate.model is not None or (not hardware and candidate.manifest["base_manifest_sha256"] != fingerprint):
        raise ValueError("Expected a non-inference applicability check of the reviewed derivative")
    outcome["standalone_bundle"] = receipt["challenger"]
    outcome["challenger_bundle"] = descriptor
    visited = set()
    if hardware:
        outcome["potential_recoveries"] = []
        outcome["method"] = "Applicability of an offered hardware recovery on earlier fingerprinted semantic reviews."

    for name, panel in spec["panels"].items():
        if monotonic() >= args.deadline - 12 or datetime.now(timezone.utc) >= deadline:
            break
        expected_panel = receipt["panels"][name]
        if panel["native_review"]["sha256"] != expected_panel["native_review_sha256"]:
            raise ValueError("The native review fingerprint changed")
        rows, products = load_panel(panel, spec["sample_seed"], read_file, candidate, candidate.manifest, folder)
        measures = Counter()
        for row in rows:
            key = name, row["id"]
            past = observed[key]
            product = products[row["id"]]
            if ((row["group"], row["expected"], row["validation_status"], product.language) !=
                    (past["group"], past["expected"], past["validation_status"], past["evaluated_input_language"])
                    or key in visited):
                raise ValueError("The package no longer sees the matched article evidence")
            if hardware:
                nominee = candidate.certified_hardware.choose(product)
                visit = bool(nominee and nominee in past["candidates"] and past["status"] == "needs_review"
                             and past["model_seconds"] is not None)
                measures["qualified_article"] += bool(nominee)
                if visit:
                    outcome["potential_recoveries"].append({
                        "panel": name, "record": row["id"], "expected": row["expected"],
                        "validation_status": row["validation_status"], "offered_path": nominee,
                    })
            else:
                visit = bool(candidate.explicit_compatibility.choose(product))
            measures["articles"] += 1
            measures["guard_applies"] += visit
            measures["expected_label_guarded"] += visit and row["expected"] is not None
            measures["prior_classified_guarded"] += visit and past["status"] == "classified"
            measures["prior_exact"] += bool(row["expected"] and past["prediction"] == row["expected"])
            measures["prior_eligible"] += row["expected"] is not None
            visited.add(key)
        outcome["native_panels"][name] = measures
        summary.update(measures)
        publish(f"Checked sealed decision applicability on {summary['articles']} native articles")
    outcome["status"] = "measured" if visited == observed.keys() else "partial"
    publish("Saved the immutable package applicability and source-match audit")


if __name__ == "__main__":
    main()
