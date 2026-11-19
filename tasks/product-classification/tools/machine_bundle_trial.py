"""Replay a frozen resolver experiment through its sealed standalone release."""

import argparse
from collections import Counter
from datetime import datetime, timedelta, timezone
from importlib import import_module
import json
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
import subprocess
import sys
from time import monotonic

from archive_trial import reader
from breadth_trial import load_panel
from build_machine_candidate import ROOT, RUN as MACHINE_RUN, TASK, build as build_machine
from build_title_candidate import RUN as TITLE_RUN, build as build_title
from framework.datasets.registry import read_jsonl
from framework.experiments.runner import now
from framework.methodology.state import digest, read_json, write_json
from framework.release_management.releases import verify
from long_trial import page
from title_trial import predicted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    spec = read_json(args.spec)
    folder = args.spec.parent
    index = spec["round"]
    state = read_json(folder / "progress.json")
    report = TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html"
    limit = datetime.fromisoformat(spec["wall_deadline"]) - timedelta(seconds=20)
    current = {"round": index, "hypothesis": spec["hypothesis"], "status": "running",
               "started_at": now(), "metrics": {}, "bundle_replay": {}}
    last_update = 0.0

    def available():
        return monotonic() < args.deadline - 20 and datetime.now(timezone.utc) < limit

    def publish(phase, force=False):
        nonlocal last_update
        if not force and monotonic() - last_update < 10:
            return
        last_update = monotonic()
        current.update(phase=phase, updated_at=now(),
                       peak_process_rss_bytes=getrusage(RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024))
        write_json(folder / f"result-{index:02}.json", current)
        page(report, state, current)

    publish("Building the pinned standalone candidate", True)
    candidate_kind = spec.get("candidate_kind", "machine")
    reference_run, builder, diagnostic, recorded_key = {
        "machine": (MACHINE_RUN, build_machine, "machine_anchor", "machine_evidence"),
        "title": (TITLE_RUN, build_title, "title_anchor", "direct_title"),
    }[candidate_kind]
    config = read_json(TASK / "experiments/configs" / f"{reference_run}.json")
    prior = next(row for row in state["rounds"] if row["round"] == config["round"])
    if prior["status"] != "measured" or not prior.get("teacher_review"):
        raise ValueError("Expected the completed reviewed comparison")
    if any(config["panels"].get(name) != panel for name, panel in spec["panels"].items()):
        raise ValueError("Standalone replay panels differ from the frozen experiment")
    diagnostics = ROOT / prior["diagnostics"]["path"]
    if digest(diagnostics) != prior["diagnostics"]["sha256"]:
        raise ValueError("The frozen decisions have changed")
    expected = {(row["suite"], row["id"]): row for row in read_jsonl(diagnostics) if row["method"] == "challenger"}
    bundle = builder()
    manifest = verify(bundle)
    current["standalone_bundle"] = {"release_id": manifest["release_id"], "path": bundle.relative_to(ROOT).as_posix(),
                                    "manifest_sha256": digest(bundle / "manifest.json")}
    subprocess.run([sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests"], cwd=bundle, check=True)
    current["standalone_bundle"]["portable_tests"] = "passed"
    stream = reader(bundle, "machine_bundle_runtime")
    classifier = import_module("machine_bundle_runtime.classifier").Classifier(bundle, args.model_dir)
    classifier.warm()
    current["device"] = classifier.model.device
    comparisons = current["bundle_replay"]
    with (folder / f"diagnostics-{index:02}.jsonl").open("x", encoding="utf-8") as output:
        for name, panel in spec["panels"].items():
            if not available():
                break
            rows, products = load_panel(panel, config["sample_seed"], stream, classifier, manifest, folder)
            outcome = comparisons[name] = {"target": panel["count"], "measured": 0, "matching": 0, "direct": 0}
            for row in rows:
                if not available():
                    break
                product = products[row["id"]]
                result, details = classifier.classify(product)
                if (result["ProductId"], result["Source"]["Locator"], result["ReleaseVersion"]) != (
                    product.product_id, product.location, manifest["release_id"]
                ):
                    raise ValueError("Standalone output lost its identifier, locator or release")
                status, leaf = predicted(result)
                prior_case = expected[name, row["id"]]
                direct = bool(details.get(diagnostic))
                matching = (status, leaf, direct) == (
                    prior_case["status"], prior_case["prediction"], prior_case[recorded_key]
                )
                outcome["measured"] += 1
                outcome["matching"] += matching
                outcome["direct"] += direct
                output.write(json.dumps({"suite": name, "id": row["id"], "status": status,
                                         "prediction": leaf, "matching": matching, "direct": direct}) + "\n")
                publish(f"Replaying {name} · {outcome['measured']}/{outcome['target']}")
    if available():
        fixtures = [
            {"sku": "SMOKE-MAINS", "Name": "230 V Heggenschaar", "Description": "Heggenschaar met netsnoer"},
            {"sku": "SMOKE-TEXTILE", "Name": "Spijkerbroek, jeansstof", "Materiaal": "98% katoen, 2% elastaan"},
        ]
        expected_codes = ["17568", "8205"]
        if candidate_kind == "title":
            fixtures.append({"sku": "SMOKE-TITLE", "ArticleName": "Whiteboard",
                             "Description": "Whiteboard, magnetisch oppervlak en aluminium lijst", "Language": "nl"})
            expected_codes.append("45771")
        response = subprocess.run(
            [sys.executable, "-B", str(bundle / "classify.py"), "--model-dir", str(args.model_dir),
             "--format", "json", "--description-language", "de"], input=json.dumps(fixtures),
            text=True, capture_output=True, check=True,
        )
        results = json.loads(response.stdout)
        receipt = Counter()
        for item, fixture, code in zip(results, fixtures, expected_codes, strict=True):
            entry = item["Classification"][0]
            fields = entry["EzBaseClassification"] or {}
            if ((item["ProductId"], item["ReleaseVersion"], entry["Status"],
                 fields.get("DescriptionLanguage"), fields.get("Classification4Id")) != (
                fixture["sku"], manifest["release_id"], "classified", "de", code
            )):
                raise ValueError("Standalone CLI replay changed its expected output")
            receipt["classified"] += 1
        current["standalone_bundle"]["independent_cli_smoke"] = dict(receipt)
    complete = (all(comparisons.get(name, {}).get("measured") == panel["count"] for name, panel in spec["panels"].items())
                and "independent_cli_smoke" in current["standalone_bundle"])
    current.update(status="measured" if complete else "partial", finished_at=now())
    publish("Saved sealed candidate replay and standalone CLI verification", True)


if __name__ == "__main__":
    main()
