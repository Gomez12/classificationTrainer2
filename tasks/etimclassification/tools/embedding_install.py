"""Seal and smoke-test a separately selectable ETIM retrieval checkpoint."""

import argparse
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from deliverables.WebTest.server import Engine
from framework.methodology.state import digest, identifier, read_json, task_path, write_json
from framework.release_management.releases import install, seal, verify
from runtime.infer import source_records
from tools.evaluate_runtime import result_is_valid
from tools.rank_install import replace_adapter


def approved_metrics(config, content):
    if not config["frozen"] or not content["complete"]:
        raise ValueError("This candidate requires a completed frozen comparison")
    metrics = {}
    verified_gain = 0
    for spec in config["panels"]:
        name = spec["name"]
        panel = content["panels"][name]
        a, b = (panel["arms"][arm]["runtime"] for arm in ("incumbent", "challenger"))
        gain = b["correct"] - a["correct"]
        if b["valid"] != panel["cases"] or gain < 0:
            raise ValueError(f"Frozen class or validity guard failed on {name}")
        if spec["features"]:
            if b["matched_features"] < a["matched_features"]:
                raise ValueError(f"Audited feature matches fell on {name}")
            verified_gain += gain
        metrics[name] = {"sample": panel["cases"], "independently_verified": spec["features"],
                         "incumbent": a, "challenger": b}
    if verified_gain <= 0:
        raise ValueError("The verified panels have no net class improvement")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    config = read_json(args.config)
    task = task_path("etimclassification")
    release = identifier(config["release"])
    assets = task / ".artifacts"
    output = task / "deliverables/candidates" / f"{release}.json"
    if output.exists():
        raise FileExistsError(output)
    experiment = read_json(task / config["confirmation"])
    results = assets / f'{experiment["id"]}.json'
    if digest(results) != config["evaluation_sha256"]:
        raise ValueError("The completed confirmation changed")
    metrics = approved_metrics(experiment, read_json(results))
    baseline = read_json(task / experiment["baseline_pointer"])
    reference = task / baseline["installed_path"]
    if digest(reference / "manifest.json") != experiment["baseline_manifest"]:
        raise ValueError("The installed reference differs from frozen confirmation")
    original = verify(reference)
    new_weights = experiment["checkpoint_files"]
    for path, expected in new_weights.items():
        if digest(task / path) != expected:
            raise ValueError(f"Selected retrieval artifact changed: {path}")
    previous_retrieval = digest(reference / "model/retrieval_adapter/adapter_model.safetensors")
    checkpoints = {path: fp for path, fp in original["checkpoints"].items() if fp != previous_retrieval}
    checkpoints.update(new_weights)
    with TemporaryDirectory(dir=assets) as temporary:
        staging = Path(temporary)
        bundle = staging / "bundle"
        shutil.copytree(reference, bundle, ignore=shutil.ignore_patterns("manifest.json", "__pycache__"))
        replace_adapter(bundle, "retrieval_adapter", task / experiment["challenger_dense"])
        write_json(bundle / "resources/evaluation-summary.json", metrics)
        seal(bundle, {
            "task_id": "etimclassification", "task_version": original["task_version"],
            "release_id": release, "status": "experimental", "models": original["models"],
            "entrypoint": original["entrypoint"], "menu_limits": original["menu_limits"],
            "checkpoints": checkpoints, "baseline": baseline["release_id"],
            "evaluation": {"run": experiment["id"], "policy": "retention-regularized retrieval",
                           "sha256": config["evaluation_sha256"]},
            "artifact_origins": {"model/retrieval_adapter/adapter_model.safetensors":
                                 experiment["challenger_dense"]},
        })
        installed = install(bundle, assets / "releases")
        pointer = {
            "release_id": release, "installed_path": installed.relative_to(task).as_posix(),
            "manifest_sha256": digest(installed / "manifest.json"), "evaluation_run": experiment["id"],
            "index_directory": f".artifacts/webtest-index/{release}",
        }
        preview = staging / "candidate.json"
        write_json(preview, pointer)
        engine = Engine("cuda", preview.relative_to(task).as_posix())
        engine.build_indexes()
        engine.prepare("10.0")
        row, = source_records(task / "deliverables/WebTest/example.xml")
        result = engine.result(row, "10.0")
        expected = {"EF008160": 4.8, "EF000063": 200.0, "EF007719": [5.0, 50.0]}
        values = {item["feature_id"]: item["value"] for item in result["features"]}
        if (result["product_id"] != "00017" or result["class_id"] != "EC000046"
                or values != expected or not result_is_valid(result, engine.catalogs["10.0"])):
            raise ValueError("The packaged WebTest failed the cable tie fixture")
        write_json(output, pointer)
        print(release, "verified catalog indexes", engine.releases, "fixture", result["class_id"],
              "features", len(result["features"]), flush=True)


if __name__ == "__main__":
    main()
