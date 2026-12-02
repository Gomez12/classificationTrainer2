"""Install a sealed alternate ETIM candidate backed by a completed frozen evaluation."""

import argparse
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from safetensors import safe_open
from safetensors.torch import save_file

from framework.methodology.state import digest, identifier, read_json, task_path, write_json
from framework.release_management.releases import install, seal, verify


def replace_adapter(bundle, name, checkpoint):
    target = bundle / "model" / name
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(checkpoint, target, ignore=shutil.ignore_patterns("README.md", "__pycache__"))


def confirmed_metrics(config, results, arm):
    if not config["frozen"] or not results["complete"]:
        raise ValueError("Candidate installation requires completed frozen confirmation")
    metrics = {}
    for spec in config["panels"]:
        panel = results["panels"][spec["name"]]
        measurements = panel["arms"][arm]
        if spec.get("features") and measurements["runtime"]["valid"] != panel["cases"]:
            raise ValueError(f'Invalid candidate outputs in {spec["name"]}')
        metrics[spec["name"]] = {name: value for name, value in measurements.items() if name != "seconds"}
    return metrics


def copy_indexes(task, previous, candidate, assets):
    source = task / previous.get("index_directory", ".artifacts/webtest-index")
    destination = task / candidate["index_directory"]
    destination.mkdir(parents=True, exist_ok=True)
    for release in sorted({p.parent.name for p in (assets / "resources/catalogs").glob("*/*.zip")}):
        name = f"{release}.safetensors"
        with safe_open(source / name, framework="pt", device="cpu") as stored:
            metadata = {"candidate_manifest": previous["manifest_sha256"], "etim_release": release,
                        "index_format": "1"}
            if stored.metadata() != metadata:
                raise ValueError(f"Old search index is incompatible for ETIM {release}")
            vectors = stored.get_tensor("vectors")
        metadata["candidate_manifest"] = candidate["manifest_sha256"]
        temporary = destination / f"{name}.part"
        save_file({"vectors": vectors}, temporary, metadata=metadata)
        temporary.replace(destination / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("configuration", type=Path)
    parser.add_argument("--release", required=True)
    parser.add_argument("--arm", required=True)
    args = parser.parse_args()
    release = identifier(args.release)
    task = task_path("etimclassification")
    config = read_json(args.configuration)
    policy = config["policies"][args.arm]
    if policy.get("title_hits") or policy.get("family_only") or policy.get("family_weight") or policy.get("gate"):
        raise ValueError("The selected policy requires an unsupported runtime path")
    variant = config["policies"][policy["reuse"]] if policy.get("reuse") else policy
    ranked = not (variant.get("lexicon_only") or not variant)
    localize = variant.get("localized") or variant.get("lexicon_only")
    if ranked and (variant.get("scorer", "challenger") != "challenger" or variant.get("order") != "retrieval"
                   or variant.get("width") != 64 or variant.get("view", "full") != "full"):
        raise ValueError("The selected ranking configuration differs from the executable policy")
    assets = task / ".artifacts"
    results = assets / f'{config["id"]}.json'
    metrics = confirmed_metrics(config, read_json(results), args.arm)
    pointer_path = task / "deliverables/candidates" / f"{release}.json"
    if pointer_path.exists():
        raise FileExistsError(pointer_path)
    active = read_json(task / "deliverables/candidate.json")
    previous = task / active["installed_path"]
    if digest(previous / "manifest.json") != active["manifest_sha256"]:
        raise ValueError("Active manifest changed")
    before = verify(previous)
    if active["manifest_sha256"] != config["candidate_manifest"] or before["models"] != config["models"]:
        raise ValueError("The active runtime differs from the frozen baseline")
    for slot, key in (("adapter", "adapter"), ("retrieval_adapter", "dense_adapter"),
                      ("feature_adapter", "feature_adapter")):
        if digest(previous / "model" / slot / "adapter_model.safetensors") != digest(
            task / config[key] / "adapter_model.safetensors"
        ):
            raise ValueError(f"The active {slot} differs from the frozen baseline")
    config_weights = config.get("checkpoints", {})
    for path, expected in config_weights.items():
        if digest(task / path) != expected:
            raise ValueError(f"Fitted artifact changed before packaging: {path}")
    with TemporaryDirectory(dir=assets) as temporary:
        bundle = Path(temporary) / "bundle"
        shutil.copytree(previous, bundle, ignore=shutil.ignore_patterns("manifest.json", "__pycache__"))
        shutil.rmtree(bundle / "runtime")
        shutil.copytree(task / "deliverables/agenttrained/runtime", bundle / "runtime",
                        ignore=shutil.ignore_patterns("__pycache__"))
        settings = read_json(bundle / "resources/inference-policy.json")
        settings.update(class_limit=256 if ranked else 64,
                        class_unknown_bias=variant.get("unknown_bias", 0),
                        feature_margin=policy.get("feature_margin", config["feature_margin"]),
                        expanded_numeric=policy.get("expanded_numeric", False))
        if ranked:
            settings.update(rerank_prefix=variant["prefix"], rerank_prior=variant["prior"])
            if variant.get("rank_locale"):
                settings["rerank_locale"] = variant["rank_locale"]
            replace_adapter(bundle, "reranker", task / config["challenger_adapter"])
        if judge := variant.get("judge"):
            replace_adapter(bundle, "adapter", task / config["extra_adapters"][judge])
        if policy.get("feature_judge") == "feature_challenger":
            replace_adapter(bundle, "feature_adapter", task / config["feature_challenger"])
        if localize:
            spec = config["lexicon"]
            if digest(task / spec["path"]) != spec["sha256"]:
                raise ValueError("German class captions changed")
            shutil.copyfile(task / spec["path"], bundle / "resources/german-class-names.tsv")
        write_json(bundle / "resources/inference-policy.json", settings)
        write_json(bundle / "resources/evaluation-summary.json", metrics)
        seal(bundle, {"task_id": "etimclassification", "task_version": before["task_version"],
                      "release_id": release, "status": "experimental", "models": before["models"],
                      "entrypoint": "python -m runtime.infer",
                      "menu_limits": {"class_search": settings["class_limit"], "class_decision": 64, "feature": 128},
                      "evaluation": {"run": config["id"], "policy": args.arm, "sha256": digest(results)},
                      "checkpoints": config_weights, "baseline": active["release_id"]})
        installed = install(bundle, assets / "releases")
    candidate = {"release_id": release, "installed_path": installed.relative_to(task).as_posix(),
                 "manifest_sha256": digest(installed / "manifest.json"),
                 "evaluation_run": config["id"], "index_directory": f".artifacts/webtest-index/{release}"}
    copy_indexes(task, active, candidate, installed)
    write_json(pointer_path, candidate)
    print(pointer_path.relative_to(task), flush=True)


if __name__ == "__main__":
    main()
