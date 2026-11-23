"""Build and smoke-test the confirmed comparison as an independent AgentTrained package."""

import argparse
import gzip
import json
import os
from pathlib import Path
import re
from resource import RUSAGE_CHILDREN, getrusage
import sys

from jsonschema import Draft202012Validator

from build_position_balanced_candidate import build
from framework.experiments.runner import now
from framework.methodology.state import ROOT, digest, read_json, write_json
from framework.release_management.releases import verify
from long_trial import TASK, page
from portable_release_trial import inspect_outputs, invoke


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
    release = spec["position_balanced_release"]
    result = {"round": number, "hypothesis": spec["hypothesis"], "status": "running",
              "started_at": now(), "metrics": {}, "device": "MPS and CPU", "release_eligible": False}

    def publish(phase):
        result.update(phase=phase, updated_at=now())
        write_json(folder / f"result-{number:02}.json", result)
        page(report, archive, result)

    publish("Building the confirmed candidate from its pinned source and study")
    bundle = build(spec["session"], release["confirmation_round"])
    manifest = verify(bundle)
    if (manifest["release_id"] != release["id"]
            or manifest["base_manifest_sha256"] != spec["reference"]["manifest_sha256"]
            or manifest["status"] != "experimental"):
        raise ValueError("The candidate manifest differs from the declared release scope")
    fingerprint = digest(bundle / "manifest.json")
    if build(spec["session"], release["confirmation_round"]) != bundle or digest(bundle / "manifest.json") != fingerprint:
        raise ValueError("The candidate bundle could not be reconstructed byte for byte")
    result["candidate"] = {"release_id": manifest["release_id"], "path": bundle.relative_to(ROOT).as_posix(),
                            "manifest_sha256": fingerprint, "files": len(manifest["artifacts"])}
    environment = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    environment.update(PYTHONHASHSEED="7", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    publish("Running the complete offline candidate test suite")
    tests = invoke(bundle, ["-m", "unittest", "discover", "-s", "tests"], args.deadline, environment)
    passed = re.search(r"Ran (\d+) tests?", tests.stderr)
    if passed is None or "skipped=" in tests.stderr:
        raise ValueError("Candidate tests did not all execute")
    result["tests_passed"] = int(passed.group(1))
    fixture = bundle / "examples/synthetic-products.json"
    with gzip.open(bundle / manifest["catalog"]["path"], "rt", encoding="utf-8") as stream:
        catalog = json.load(stream)["nodes"]
    schema = Draft202012Validator(read_json(bundle / "schemas/product-result.schema.json"))
    outcomes = {}
    devices = {}
    for device in ("mps", "cpu"):
        publish(f"Checking the independent offline candidate CLI on {device.upper()}")
        execution = invoke(bundle, ["classify.py", "--input", str(fixture), "--model-dir", str(args.model_dir),
                                    "--device", device], args.deadline, environment)
        outcomes[device], statuses = inspect_outputs(execution.stdout, manifest, catalog, schema)
        devices[device] = {"statuses": statuses, "records": len(outcomes[device])}
    result.update(status="measured", finished_at=now(), verification={
        "devices": devices, "offline": True, "rebuild_matches": True, "fixture_sha256": digest(fixture),
        "matching_structured_outputs": sum(cpu == mps for cpu, mps in zip(outcomes["cpu"], outcomes["mps"], strict=True)),
    }, peak_process_rss_bytes=getrusage(RUSAGE_CHILDREN).ru_maxrss * (1 if sys.platform == "darwin" else 1024))
    publish("Passed the candidate build, package tests and independent offline CLI")


if __name__ == "__main__":
    main()
