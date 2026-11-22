"""Retrieve one pinned public model and seal a reproducible experimental bundle."""

import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic

from framework.experiments.runner import now
from framework.methodology.state import ROOT, digest, identifier, read_json, write_json
from framework.release_management.releases import install, seal, verify
from framework.training.governance import verify_models
from long_trial import TASK, page


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True, type=Path)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--deadline", required=True, type=float)
    args = parser.parse_args()
    spec = read_json(args.spec)
    folder, number = args.spec.parent, spec["round"]
    history = read_json(folder / "progress.json")
    report = TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html"
    wall = datetime.fromisoformat(spec["wall_deadline"]) - timedelta(seconds=25)
    end = args.deadline - 25
    record = {"round": number, "hypothesis": spec["hypothesis"], "started_at": now(), "status": "running",
              "device": "cpu", "metrics": {}, "model_artifacts": {}}

    def publish(phase):
        record.update(phase=phase, updated_at=now())
        write_json(folder / f"result-{number:02}.json", record)
        page(report, history, record)

    def remaining():
        return max(0, min(end - monotonic(), (wall - datetime.now(timezone.utc)).total_seconds()))

    publish("Checking the registered model source and unchanged reference bundle")
    model, = spec["models"]
    verify_models([model])
    control = spec["model_download"]
    store = ROOT / ".artifacts/releases/product-classification"
    predecessor = store / identifier(spec["bundle"])
    reference = verify(predecessor)
    checksum = digest(predecessor / "manifest.json")
    if checksum != spec["reference"]["manifest_sha256"]:
        raise ValueError("The original comparison bundle changed")
    base_model, = reference["models"]
    registry = tuple(sorted(base_model["files"]))
    if model["source"] == base_model["source"] or "model.safetensors" not in control["public_sha256"]:
        raise ValueError("Provide an independent model and its publisher tensor checksum")
    if set(control["public_sha256"]) - set(registry) or any(Path(name).name != name for name in registry):
        raise ValueError("Expected the established, flat model artifact inventory")
    directory = ROOT / ".artifacts/models" / identifier(control["storage_name"]) / model["revision"]
    if not directory.resolve().is_relative_to(ROOT / ".artifacts/models"):
        raise ValueError("Model files must stay under the project artifact root")
    directory.mkdir(parents=True, exist_ok=True)
    family = model["source"].split("huggingface.co/", 1)[1]
    inventories = record["model_artifacts"]
    for name in sorted(registry, key=lambda value: (value == "model.safetensors", value)):
        target = directory / name
        partial = target.with_suffix(target.suffix + ".partial")
        url = f"{model['source']}/resolve/{model['revision']}/{name}"
        if target.is_symlink() or partial.is_symlink():
            raise ValueError("Model artifact files cannot be symlinks")
        if remaining() < 12:
            record.update(status="partial", finished_at=now())
            publish("Saved completed and partial model files for a later review")
            return
        if not target.exists():
            command = ["curl", "-q", "--fail", "--location", "--silent", "--show-error", "--proto", "=https",
                       "--proto-redir", "=https", "--retry", "2", "--connect-timeout", "12",
                       "--max-time", str(int(remaining())), "--continue-at", "-", "--output", str(partial), url]
            with subprocess.Popen(command) as process:
                while process.poll() is None:
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        size = partial.stat().st_size if partial.exists() else 0
                        publish(f"Downloading {name} · {size / 1_000_000:.1f} MB")
                if process.returncode:
                    record.update(status="partial", finished_at=now(), download_failure=process.returncode,
                                  pending_file=name, partial_bytes=partial.stat().st_size if partial.exists() else 0)
                    publish("The model transfer stopped with a resumable local file")
                    return
            checked = digest(partial)
            expected = control["public_sha256"].get(name)
            if not partial.stat().st_size or expected and checked != expected:
                raise ValueError(f"The received model artifact does not match its expected digest: {name}")
            partial.replace(target)
        else:
            checked = digest(target)
        if (expected := control["public_sha256"].get(name)) and checked != expected:
            raise ValueError(f"The pinned model artifact does not match its publisher checksum: {name}")
        inventories[name] = {"sha256": checked, "bytes": target.stat().st_size, "url": url}
        publish(f"Verified {len(inventories)}/{len(registry)} pinned files")

    configuration = read_json(directory / "config.json")
    original_configuration = read_json(args.model_dir / "config.json")
    for key in ("architectures", "hidden_size", "intermediate_size", "layer_types", "vocab_size"):
        if configuration[key] != original_configuration[key]:
            raise ValueError(f"The alternate checkpoint differs in architecture field {key}")
    record["review_code_files"] = [name for name in registry if name.endswith(".py")
                                   and inventories[name]["sha256"] != base_model["files"][name]]
    new_model = {
        **model, "id": f"hf:{family}@{model['revision']}", "version": model["revision"],
        "adaptation": "none", "license_url": f"{model['source']}/blob/{model['revision']}/LICENSE",
        "license": "LFM Open License v1.0", "download_path": directory.relative_to(ROOT).as_posix(),
        "files": {name: item["sha256"] for name, item in inventories.items()},
    }
    release = identifier(control["research_bundle"])
    with TemporaryDirectory(dir=folder) as staging:
        bundle = Path(staging) / release
        shutil.copytree(predecessor, bundle, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        write_json(bundle / "model/reference.json", new_model)
        origins = {**reference.get("artifact_origins", {}), "model/reference.json": new_model["id"]}
        seal(bundle, {**reference, "release_id": release, "status": "experimental",
                      "base_release": reference["release_id"], "base_manifest_sha256": checksum,
                      "experiment": spec["id"], "models": [new_model], "artifact_origins": origins,
                      "evaluation": {"status": "awaiting_teacher_model_and_quality_review"}})
        target = install(bundle, store)
    downloaded = record["downloaded_bundle"] = {
        "release_id": release, "manifest_sha256": digest(target / "manifest.json"),
        "path": target.relative_to(ROOT).as_posix(), "reference": new_model,
    }
    downloaded["total_bytes"] = sum(file["bytes"] for file in inventories.values())
    record.update(status="measured", finished_at=now())
    publish("Saved the alternate source and verified experimental model bundle")


if __name__ == "__main__":
    main()
