"""Package a confirmed class and feature policy for the local ETIM deliverables."""

import argparse
from functools import partial
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from framework.methodology.state import digest, identifier, read_json, task_path, write_json
from framework.release_management.releases import install, seal, verify
from tools.rank_install import copy_indexes, replace_adapter


def verified_json(task, spec):
    path = task / spec["path"]
    if digest(path) != spec["sha256"]:
        raise ValueError(f"Confirmed input changed: {spec['path']}")
    return read_json(path)


def aggregate(records, before, after, panels):
    measurements = {}
    for name in panels:
        record = records["panels"][name]
        if record["arms"][after]["runtime"]["valid"] != record["cases"]:
            raise ValueError(f"Catalog validity failed for {name}")
        measurements[name] = {
            arm: {key: values[key] for key in ("runtime", "known_class", "known_class_by_type") if key in values}
            for arm in (before, after) for values in (record["arms"][arm],)
        }
    return measurements


def rebuild_indexes(task, staging, bundle, candidate, cfg):
    from deliverables.WebTest.server import Engine
    from tools.gpu_capacity import wait_for_gpu

    temporary = staging / "candidate.json"
    indexes = staging / "indexes"
    pointer = {**candidate, "installed_path": bundle.relative_to(task).as_posix(),
               "index_directory": indexes.relative_to(task).as_posix()}
    write_json(temporary, pointer)
    engine = Engine("cuda", temporary.relative_to(task).as_posix())
    engine.load_model(cuda_capacity=partial(wait_for_gpu, cfg["gpu_headroom_mib"], cfg["gpu_wait_seconds"]))
    engine.build_indexes()
    if {file.stem for file in indexes.glob("*.safetensors")} != set(engine.releases):
        raise ValueError("An ETIM release index is missing")
    return indexes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    cfg = read_json(parser.parse_args().config)
    task = task_path("etimclassification")
    release = identifier(cfg["release"])
    artifacts = task / ".artifacts"
    pointer_out = task / "deliverables/candidates" / f"{release}.json"
    if pointer_out.exists():
        raise FileExistsError(pointer_out)
    class_results = verified_json(task, cfg["class_evaluation"])
    feature_results = verified_json(task, cfg["feature_evaluation"])
    if not class_results["complete"] or not feature_results["complete"]:
        raise ValueError("Candidate packaging requires completed frozen evaluations")
    panels = cfg["verified_panels"]
    class_arm, feature_arm = cfg["class_arm"], cfg["feature_arm"]
    classes = aggregate(class_results, "incumbent", class_arm, panels)
    features = aggregate(feature_results, "incumbent", feature_arm, panels)
    breadth = {}
    additional_breadth = cfg.get("additional_breadth_evaluations", [])
    breadth_specs = [spec for spec in (cfg.get("breadth_evaluation"), *additional_breadth) if spec]
    for breadth_spec in breadth_specs:
        results = verified_json(task, breadth_spec)
        if not results["complete"]:
            raise ValueError("The breadth confirmation is incomplete")
        scope = aggregate(results, "incumbent", breadth_spec["arm"], breadth_spec["panels"])
        if any(panel[breadth_spec["arm"]]["runtime"]["correct"] < panel["incumbent"]["runtime"]["correct"]
               for panel in scope.values()):
            raise ValueError("The breadth policy reduced exact class accuracy")
        breadth.update(scope)
    language = {}
    if language_spec := cfg.get("language_evaluation"):
        results = verified_json(task, language_spec)
        if not results["complete"]:
            raise ValueError("The multilingual confirmation is incomplete")
        arm = language_spec["arm"]
        language = aggregate(results, "incumbent", arm, language_spec["panels"])
        for panel in language.values():
            before, after = (panel[name]["runtime"] for name in ("incumbent", arm))
            if after["correct"] < before["correct"] or after.get("matched_features", 0) < before.get("matched_features", 0):
                raise ValueError("The multilingual policy regressed in class or feature decisions")
    retrieval = {}
    retrieval_spec = cfg.get("retrieval_evaluation")
    if retrieval_spec:
        results = verified_json(task, retrieval_spec)
        if not results["complete"]:
            raise ValueError("The retrieval confirmation is incomplete")
        arm = retrieval_spec["arm"]
        retrieval = aggregate(results, "incumbent", arm, retrieval_spec["panels"])
        for panel in retrieval.values():
            before, after = (panel[name]["runtime"] for name in ("incumbent", arm))
            if after["correct"] < before["correct"] or after.get("matched_features", 0) < before.get("matched_features", 0):
                raise ValueError("The trained retriever regressed in class or feature decisions")
    if any(p[class_arm]["runtime"]["correct"] < p["incumbent"]["runtime"]["correct"]
           for p in classes.values()):
        raise ValueError("The confirmed class policy regressed")
    if any(p[feature_arm]["runtime"]["matched_features"] < p["incumbent"]["runtime"]["matched_features"]
           for p in features.values()):
        raise ValueError("The confirmed feature policy regressed")
    previous = read_json(task / cfg["baseline"])
    reference = task / previous["installed_path"]
    if previous["manifest_sha256"] != cfg["baseline_manifest"] or digest(reference / "manifest.json") != cfg["baseline_manifest"]:
        raise ValueError("The baseline bundles differ from the frozen evaluations")
    reference_manifest = verify(reference)
    roles = cfg["class_roles"]
    if digest(task / roles["path"]) != roles["sha256"]:
        raise ValueError("The class role table changed")
    adapters = {slot: cfg[slot] for slot in ("verifier", "feature_adapter", "feature_witness",
                                            "epbd_verifier", "retrieval_adapter")
                if cfg.get(slot)}
    if bool(cfg["policy"].get("epbd_verifier")) != ("epbd_verifier" in adapters):
        raise ValueError("The workbook verifier policy and checkpoint must be packaged together")
    if bool(retrieval_spec) != ("retrieval_adapter" in adapters):
        raise ValueError("A new retrieval adapter requires its complete frozen confirmation")
    checkpoint_files = {}
    for entry in adapters.values():
        for path, expected in entry["files"].items():
            if digest(task / path) != expected:
                raise ValueError(f"Adapter payload changed: {path}")
            checkpoint_files[path] = expected
    with TemporaryDirectory(dir=artifacts) as directory:
        staging = Path(directory)
        bundle = staging / "bundle"
        shutil.copytree(reference, bundle, ignore=shutil.ignore_patterns("manifest.json", "__pycache__"))
        shutil.rmtree(bundle / "runtime")
        shutil.copytree(task / "deliverables/agenttrained/runtime", bundle / "runtime",
                        ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copyfile(task / roles["path"], bundle / "resources/class-roles.tsv")
        if role_spec := cfg.get("native_pdf_roles"):
            native_path = task / role_spec["path"]
            if digest(native_path) != role_spec["sha256"]:
                raise ValueError("The native PDF role table changed")
            shutil.copyfile(native_path, bundle / "resources/native-pdf-roles.tsv")
        for slot, entry in adapters.items():
            replace_adapter(bundle, slot, task / entry["path"])
        settings = read_json(bundle / "resources/inference-policy.json")
        settings.update(cfg["policy"])
        write_json(bundle / "resources/inference-policy.json", settings)
        write_json(bundle / "resources/evaluation-summary.json", {"class": classes, "feature": features,
                                                                    "breadth": breadth, "language": language,
                                                                    "retrieval": retrieval})
        seal(bundle, {
            "task_id": "etimclassification", "task_version": reference_manifest["task_version"],
            "release_id": release, "status": "experimental", "models": reference_manifest["models"],
            "entrypoint": reference_manifest["entrypoint"], "menu_limits": reference_manifest["menu_limits"],
            "checkpoints": {**reference_manifest.get("checkpoints", {}), **checkpoint_files},
            "baseline": previous["release_id"], "evaluation": cfg["feature_evaluation"],
            "class_evaluation": cfg["class_evaluation"], "breadth_evaluation": cfg.get("breadth_evaluation"),
            "additional_breadth_evaluations": additional_breadth,
            "language_evaluation": cfg.get("language_evaluation"),
            "retrieval_evaluation": retrieval_spec,
        })
        selected = (additional_breadth[-1] if additional_breadth else
                    retrieval_spec or cfg.get("language_evaluation") or cfg.get("breadth_evaluation"))
        selected = selected or cfg["feature_evaluation"]
        candidate = {
            "release_id": release, "manifest_sha256": digest(bundle / "manifest.json"),
            "evaluation_run": selected["run"], "index_directory": f".artifacts/webtest-index/{release}",
        }
        indexes = rebuild_indexes(task, staging, bundle, candidate, cfg) if retrieval_spec else None
        ready = install(bundle, artifacts / "releases")
        candidate["installed_path"] = ready.relative_to(task).as_posix()
        if indexes:
            target = task / candidate["index_directory"]
            target.parent.mkdir(parents=True, exist_ok=True)
            indexes.rename(target)
        else:
            copy_indexes(task, previous, candidate, ready)
    write_json(pointer_out, candidate)
    print(release, "installed with verified indexes", flush=True)


if __name__ == "__main__":
    main()
