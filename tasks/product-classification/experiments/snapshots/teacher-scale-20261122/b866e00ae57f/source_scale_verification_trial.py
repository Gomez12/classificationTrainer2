"""Verify the retained source-scale artifacts and run the sealed package independently."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic

from jsonschema import Draft202012Validator

from catalog_breadth_data import Catalog
from framework.datasets.registry import read_jsonl, validate_split_groups
from framework.experiments.runner import now
from framework.methodology.state import ROOT, digest, identifier, read_json, write_json
from framework.release_management.releases import verify
from framework.training.governance import verify_models
from long_trial import TASK, page


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    spec = read_json(args.spec)
    folder = args.spec.parent
    round_number = spec["round"]
    archive = read_json(folder / "progress.json")
    report = TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html"
    result = {"round": round_number, "hypothesis": spec["hypothesis"], "metrics": {}, "status": "running"}

    def publish(phase):
        result.update(phase=phase, updated_at=now())
        write_json(folder / f"result-{round_number:02}.json", result)
        page(report, archive, result)

    publish("Verifying model, catalog, checkpoints and all sealed data archives")
    bundle = ROOT / ".artifacts/releases/product-classification" / identifier(spec["bundle"])
    manifest = verify(bundle)
    if digest(bundle / "manifest.json") != spec["reference"]["manifest_sha256"]:
        raise ValueError("The recommended package changed since session preparation")
    verify_models(manifest["models"])
    catalog = Catalog(bundle / manifest["catalog"]["path"])
    splits = {}
    checked = []
    for relative, expected in spec["verification"]["datasets"].items():
        descriptor = (TASK / relative).resolve()
        if not descriptor.is_relative_to(TASK / "datasets") or digest(descriptor) != expected:
            raise ValueError("A published dataset manifest changed")
        metadata = read_json(descriptor)
        if "pools" in metadata:
            storage = ROOT / metadata["storage"]
            for entry in metadata["pools"].values():
                path = (storage / entry["path"]).resolve()
                if not path.is_relative_to(ROOT / ".artifacts/source-pools") or digest(path) != entry["sha256"]:
                    raise ValueError("A private raw pool is unavailable or changed")
                checked.append(path.relative_to(ROOT).as_posix())
            continue
        data = descriptor.with_name(descriptor.name.removesuffix(".manifest.json") + ".jsonl")
        if digest(data) != metadata["sha256"]:
            raise ValueError("A synthetic corpus fingerprint changed")
        if metadata["split"] != "train" or "audited" in metadata["dataset_id"]:
            splits[metadata["split"]] = read_jsonl(data)
        checked.append(data.relative_to(ROOT).as_posix())
    validate_split_groups(splits, lambda row: (row["group"], row["evidence_key"]))
    for path in spec["verification"]["checkpoints"]:
        descriptor = read_json(TASK / path)
        stored = (TASK / descriptor["archive"]).resolve()
        raw = (ROOT / descriptor["path"]).resolve()
        if not stored.is_relative_to(TASK / "experiments/artifacts") or not raw.is_relative_to(folder):
            raise ValueError("An adapter location escaped its verified storage")
        for filename, expected in descriptor["files"].items():
            if Path(filename).name != filename or any(digest(loc / filename) != expected for loc in (stored, raw)):
                raise ValueError("Archived adapter file differs from the fitted checkpoint")
        for name, key in (("LICENSE", "license_sha256"), ("training-progress.json", "history_sha256")):
            if digest(stored / name) != descriptor[key]:
                raise ValueError("Adapter provenance differs")
    result["artifact_inventory"] = {
        "data_files": len(checked), "verified_checkpoints": len(spec["verification"]["checkpoints"]),
        "verified_model": manifest["models"][0]["id"], "bundle": manifest["release_id"],
        "catalog": catalog.version, "synthetic_splits": {key: len(rows) for key, rows in splits.items()},
    }
    publish("Running the sealed classification CLI in its own directory")
    fixture = [
        {"sku": "SCALE-SMOKE-1", "Name": "Spijkerbroek, jeansstof", "Materiaal": "98% katoen, 2% elastaan"},
        {"sku": "SCALE-SMOKE-2", "name": "Automatische kabelstripper", "description": "Handtang voor het strippen van isolatie."},
        {"sku": "SCALE-SMOKE-3", "name": "Vervangingsartikel", "attributes": {"Compatibility": "Alleen passend op camera."}},
        {"name": "Artikel zonder identificatie"},
    ]
    with TemporaryDirectory(dir=folder) as temporary:
        products = Path(temporary) / "smoke.json"
        write_json(products, fixture)
        clean = {name: value for name, value in os.environ.items() if name != "PYTHONPATH"}
        command = [sys.executable, "-B", "classify.py", "--model-dir", str(args.model_dir),
                   "--input", str(products), "--description-language", "nl-NL"]
        process = subprocess.run(command, cwd=bundle, env=clean, capture_output=True, text=True,
                                 check=True, timeout=max(2, args.deadline - monotonic() - 12))
    rows = json.loads(process.stdout)
    schema = bundle / "schemas/product-result.schema.json"
    validate = Draft202012Validator(read_json(schema)).validate
    if len(rows) != len(fixture):
        raise ValueError("The independent CLI lost a product")
    counts = Counter()
    for item, expected in zip(rows, fixture, strict=True):
        validate(item)
        if item["ProductId"] != expected.get("sku") or item["ReleaseVersion"] != manifest["release_id"]:
            raise ValueError("The independent CLI lost the product identity or release")
        entry, = item["Classification"]
        counts[entry["Status"]] += 1
        if leaf := entry["EzBaseClassification"]:
            key = "/".join(leaf[f"Classification{i}Id"] for i in range(1, 5))
            if catalog.result(key, leaf["DescriptionLanguage"]) != leaf:
                raise ValueError("The independent CLI issued an inconsistent category")
    if counts["error"] or not counts["classified"] or not counts["invalid_input"] or not counts["needs_review"]:
        raise ValueError(f"The standalone smoke tests did not exercise expected outcomes: {counts}")
    result.update(status="measured", independent_cli={
        "input_records": len(fixture), "validated_outputs": len(rows), "status_counts": counts,
        "schema_sha256": digest(schema), "reported_model": manifest["models"][0]["id"],
    })
    publish("The independent CLI, pinned artifacts and output contracts passed")


if __name__ == "__main__":
    main()
