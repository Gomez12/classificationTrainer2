"""Compare sealed packages through their independent offline CLI."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import gzip
import json
import os
from pathlib import Path
import re
from resource import RUSAGE_CHILDREN, getrusage
import subprocess
import sys
from time import monotonic

from jsonschema import Draft202012Validator

from framework.experiments.runner import now
from framework.methodology.state import ROOT, digest, identifier, read_json, write_json
from framework.release_management.releases import verify
from long_trial import TASK, page


def rebuild_packages(spec, store, deadline):
    from build_declared_interface_candidate import build as build_interface
    from build_rated_mortise_candidate import build as build_mortise
    from build_tool_function_candidate import build as build_tool

    builders = {"v0.4.44-verified-tool-function-rc.1": build_tool,
                "v0.4.46-declared-interface-rc.1": build_interface,
                "v0.4.47-rated-mortise-rc.1": build_mortise}
    results = {}
    for request in spec:
        name = identifier(request["release"])
        if name in results or monotonic() >= deadline - 10:
            raise ValueError("Expected distinct package recipes within the authorized interval")
        installed = store / name
        verify(installed)
        fingerprint = digest(installed / "manifest.json")
        if fingerprint != request["manifest_sha256"]:
            raise ValueError("The previously verified package changed before reconstruction")
        rebuilt = builders[name]()
        manifest = verify(rebuilt)
        if rebuilt != installed or digest(rebuilt / "manifest.json") != fingerprint:
            raise ValueError("The reconstructed package differs from the sealed reference")
        results[name] = {"manifest_sha256": fingerprint, "artifacts_verified": len(manifest["artifacts"])}
    return results


def invoke(bundle, arguments, deadline, environment):
    try:
        return subprocess.run(
            [sys.executable, "-B", *arguments], cwd=bundle, env=environment,
            capture_output=True, text=True, check=True, timeout=max(1, deadline - monotonic() - 5),
        )
    except subprocess.CalledProcessError as error:
        raise RuntimeError(f"Standalone verification exited with {error.returncode}\n{error.stderr[-3000:]}") from error


def inspect_outputs(output, manifest, catalog, schema, length=4,
                    required_statuses=("classified", "needs_review", "invalid_input")):
    results = json.loads(output)
    if not isinstance(results, list) or len(results) != length:
        raise ValueError("The published fixture yielded a different number of results")
    statuses = Counter()
    for result in results:
        schema.validate(result)
        if result.pop("ReleaseVersion") != manifest["release_id"]:
            raise ValueError("The runtime did not report the selected release")
        for entry in result["Classification"]:
            statuses[entry["Status"]] += 1
            if detail := entry["EzBaseClassification"]:
                path = "/".join(detail[f"Classification{depth}Id"] for depth in range(1, 5))
                if (path not in catalog or entry["ClassificationVersion"] != manifest["catalog"]["version"]
                        or any(catalog["/".join(path.split("/")[:depth])][detail["DescriptionLanguage"]]
                               != detail[f"Classification{depth}Description"] for depth in range(1, 5))):
                    raise ValueError("The CLI result does not match the pinned official taxonomy")
    if any(not statuses[status] for status in required_statuses) or statuses["error"]:
        raise ValueError("The fixture did not exercise its required outcomes")
    return results, statuses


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
    started = monotonic()
    wall_remaining = (datetime.fromisoformat(spec["wall_deadline"]) - datetime.now(timezone.utc)).total_seconds()
    deadline = min(args.deadline, started + wall_remaining)
    result_path = folder / f"result-{spec['round']:02}.json"
    result = {"round": spec["round"], "hypothesis": spec["hypothesis"], "status": "running",
              "started_at": now(), "metrics": {}, "device": "MPS and CPU", "portable_verification": {}}

    def publish(phase):
        result.update(phase=phase, updated_at=now(), elapsed_seconds=monotonic() - started,
                      peak_process_rss_bytes=getrusage(RUSAGE_CHILDREN).ru_maxrss
                      * (1 if sys.platform == "darwin" else 1024))
        write_json(result_path, result)
        page(report, archive, result)

    environment = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    environment.update(PYTHONHASHSEED="7", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    store = ROOT / ".artifacts/releases/product-classification"
    if builds := spec.get("rebuild_from_source"):
        result["device"] = "CPU"
        publish("Reconstructing the reviewed runtime packages from versioned local sources")
        result["portable_verification"]["reconstructed_packages"] = rebuild_packages(builds, store, deadline)
        result.update(status="measured", finished_at=now())
        publish("Reconstructed the three sealed packages and verified their exact manifests")
        return
    result["portable_verification"]["python_hash_seed"] = 7
    result["portable_verification"]["offline"] = True
    outputs = {}
    for side, devices in (("reference", ("mps",)), ("challenger", ("mps", "cpu"))):
        requested = spec[side]
        bundle = store / identifier(requested["release"])
        publish(f"Verifying the independent {side} bundle and its pinned file inventory")
        manifest = verify(bundle)
        if digest(bundle / "manifest.json") != requested["manifest_sha256"]:
            raise ValueError("The package manifest differs from the sealed comparison")
        fixture = bundle / "examples/synthetic-products.json"
        with gzip.open(bundle / manifest["catalog"]["path"], "rt", encoding="utf-8") as stream:
            catalog = json.load(stream)["nodes"]
        schema = Draft202012Validator(read_json(bundle / "schemas/product-result.schema.json"))
        if side == "challenger":
            publish("Running the complete portable unittest suite")
            completed = invoke(bundle, ["-m", "unittest", "discover", "-s", "tests"], deadline, environment)
            match = re.search(r"Ran (\d+) tests?", completed.stderr)
            if match is None or "skipped=" in completed.stderr:
                raise ValueError("The standalone test suite did not run completely")
            result["portable_verification"]["portable_tests_passed"] = int(match.group(1))
        for device in devices:
            label = f"{side}_{device}"
            publish(f"Validating the standalone {side} CLI on {device.upper()}")
            completed = invoke(bundle, ["classify.py", "--input", str(fixture), "--model-dir", str(args.model_dir),
                                        "--device", device], deadline, environment)
            outputs[label], counts = inspect_outputs(completed.stdout, manifest, catalog, schema)
            result["portable_verification"][label] = {"statuses": dict(counts), "records": len(outputs[label]),
                                                      "fixture_sha256": digest(fixture)}
            if side == "challenger" and (probe := spec.get("explicit_compatibility_cli_fixture")):
                source = (TASK / probe["path"]).resolve()
                if not source.is_relative_to(TASK / "experiments/candidates") or digest(source) != probe["sha256"]:
                    raise ValueError("The reviewed compatibility fixture changed")
                checked = invoke(bundle, ["classify.py", "--input", str(source), "--model-dir", str(args.model_dir),
                                          "--device", device], deadline, environment)
                records, _ = inspect_outputs(checked.stdout, manifest, catalog, schema, 1, ("needs_review",))
                item, = records[0]["Classification"]
                if (records[0]["ProductId"] != probe["product_id"]
                        or item["Reason"] != {"Code": "insufficient_information"}):
                    raise ValueError("The independent CLI lost the product or its explicit review reason")
                result["portable_verification"][label]["independent_compatibility_review"] = {
                    "fixture_sha256": probe["sha256"], "status": item["Status"], "reason": item["Reason"]["Code"],
                }
    if pi := spec.get("pi_tui"):
        executable = (ROOT / pi["path"]).resolve()
        if not executable.is_relative_to(ROOT / ".artifacts/pi") or digest(executable) != pi["sha256"]:
            raise ValueError("The selected local Pi executable changed")
        publish("Testing the installed Pi extension in an isolated offline terminal")
        checked = invoke(bundle, [str(TASK / "tools/test_pi.py"), "--pi", str(executable),
                                 "--model-dir", str(args.model_dir), "--expect-release", manifest["release_id"]],
                         deadline, {**environment, "AGENTTRAINED_BUNDLE": str(bundle)})
        result["portable_verification"]["pi_tui"] = json.loads(checked.stdout)
    if spec.get("repository_tests"):
        publish("Checking the repository framework and task tests")
        for name, location in (("framework", ROOT / "framework/tests"), ("task", TASK / "tests")):
            completed = invoke(ROOT, ["-m", "unittest", "discover", "-s", str(location)], deadline, environment)
            match = re.search(r"Ran (\d+) tests?", completed.stderr)
            if match is None or "skipped=" in completed.stderr:
                raise ValueError(f"The {name} repository test suite did not complete")
            result["portable_verification"][f"{name}_tests_passed"] = int(match.group(1))
    if outputs["reference_mps"] != outputs["challenger_mps"]:
        raise ValueError("The independent MPS CLI changed structured results")
    result["portable_verification"]["mps_full_output_matches"] = len(outputs["reference_mps"])
    result["portable_verification"]["cpu_full_output_matches_mps"] = sum(
        cpu == mps for cpu, mps in zip(outputs["challenger_cpu"], outputs["challenger_mps"], strict=True))
    result["status"] = "measured"
    publish("Passed the independent offline CLI and portable unit tests")


if __name__ == "__main__":
    main()
