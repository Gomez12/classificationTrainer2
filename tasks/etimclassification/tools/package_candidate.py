"""Seal and install an experimental ETIM bundle with the tested runtime settings."""

import argparse
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from framework.methodology.state import ROOT, digest, read_json, task_path, write_json
from framework.release_management.releases import install, seal


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("evaluation_config", type=Path)
    cli.add_argument("--release", required=True)
    args = cli.parse_args()
    task = task_path("etimclassification")
    config = read_json(args.evaluation_config)
    adapter = ROOT / config["adapter"]
    assets = ROOT / ".artifacts/etimclassification"
    score_path = assets / f'{config["id"]}.json'
    results = read_json(score_path)
    for panel in config["panels"]:
        candidate = results["panels"][panel["name"]]["adapter"]["overall"]
        if not candidate["cases"] or candidate["valid"] != candidate["cases"]:
            raise ValueError(f"Invalid runtime results for {panel['name']}")
    with TemporaryDirectory(dir=assets) as directory:
        bundle = Path(directory) / "bundle"
        shutil.copytree(task / "deliverables/agenttrained", bundle, ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copytree(adapter, bundle / "model/adapter", ignore=shutil.ignore_patterns("README.md"))
        if config.get("dense_adapter"):
            dense_adapter = ROOT / config["dense_adapter"]
            shutil.copytree(dense_adapter, bundle / "model/retrieval_adapter", ignore=shutil.ignore_patterns("README.md"))
        if config.get("feature_adapter"):
            feature_adapter = ROOT / config["feature_adapter"]
            shutil.copytree(feature_adapter, bundle / "model/feature_adapter", ignore=shutil.ignore_patterns("README.md"))
        sources = read_json(task / "references/catalog-sources.json")
        write_json(bundle / "resources/catalog-sources.json", sources)
        for snapshot in sources:
            source = task / "references" / snapshot["path"]
            if digest(source) != snapshot["sha256"]:
                raise ValueError(f"Catalog checksum mismatch: {source.name}")
            target = bundle / "resources/catalogs" / snapshot["release"] / source.name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        policy = {key: config[key] for key in ("search", "class_margin", "feature_margin",
                                              "class_unknown_bias", "class_rank_prior")}
        write_json(bundle / "resources/inference-policy.json", policy)
        summary = {panel: {arm: measures["overall"] for arm, measures in pair.items()}
                   for panel, pair in results["panels"].items()}
        write_json(bundle / "resources/evaluation-summary.json", summary)
        seal(bundle, {"task_id": "etimclassification", "task_version": read_json(task / "TASK_STATE.json")["task_version"],
                      "release_id": args.release, "status": "experimental", "models": config["models"],
                      "entrypoint": "python -m runtime.infer", "menu_limits": {"class": 64, "feature": 128},
                      "evaluation": {"run": config["id"], "path": score_path.relative_to(ROOT).as_posix(),
                                     "sha256": digest(score_path)},
                      "adaptation": {"path": config["adapter"], "sha256": digest(adapter / "adapter_model.safetensors")},
                      "retrieval_adaptation": config.get("dense_adapter"),
                      "feature_adaptation": config.get("feature_adapter")})
        installed = install(bundle, assets / "releases")
    write_json(task / "deliverables/candidate.json", {
        "release_id": args.release, "installed_path": installed.relative_to(ROOT).as_posix(),
        "manifest_sha256": digest(installed / "manifest.json"),
        "evaluation_run": config["id"],
    })
    print(installed.relative_to(ROOT))


if __name__ == "__main__":
    main()
