"""Package a confirmed class and feature policy for the local ETIM deliverables."""

import argparse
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
    if breadth_spec := cfg.get("breadth_evaluation"):
        results = verified_json(task, breadth_spec)
        if not results["complete"]:
            raise ValueError("The breadth confirmation is incomplete")
        breadth = aggregate(results, "incumbent", breadth_spec["arm"], breadth_spec["panels"])
        if any(panel[breadth_spec["arm"]]["runtime"]["correct"] < panel["incumbent"]["runtime"]["correct"]
               for panel in breadth.values()):
            raise ValueError("The breadth policy reduced exact class accuracy")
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
    adapters = {slot: cfg[slot] for slot in ("verifier", "feature_adapter", "feature_witness", "epbd_verifier")
                if cfg.get(slot)}
    if bool(cfg["policy"].get("epbd_verifier")) != ("epbd_verifier" in adapters):
        raise ValueError("The workbook verifier policy and checkpoint must be packaged together")
    checkpoint_files = {}
    for entry in adapters.values():
        for path, expected in entry["files"].items():
            if digest(task / path) != expected:
                raise ValueError(f"Adapter payload changed: {path}")
            checkpoint_files[path] = expected
    with TemporaryDirectory(dir=artifacts) as staging:
        bundle = Path(staging) / "bundle"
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
                                                                    "breadth": breadth, "language": language})
        seal(bundle, {
            "task_id": "etimclassification", "task_version": reference_manifest["task_version"],
            "release_id": release, "status": "experimental", "models": reference_manifest["models"],
            "entrypoint": reference_manifest["entrypoint"], "menu_limits": reference_manifest["menu_limits"],
            "checkpoints": {**reference_manifest.get("checkpoints", {}), **checkpoint_files},
            "baseline": previous["release_id"], "evaluation": cfg["feature_evaluation"],
            "class_evaluation": cfg["class_evaluation"], "breadth_evaluation": cfg.get("breadth_evaluation"),
            "language_evaluation": cfg.get("language_evaluation"),
        })
        ready = install(bundle, artifacts / "releases")
    selected_evaluation = cfg.get("language_evaluation") or cfg.get("breadth_evaluation") or cfg["feature_evaluation"]
    candidate = {
        "release_id": release, "installed_path": ready.relative_to(task).as_posix(),
        "manifest_sha256": digest(ready / "manifest.json"),
        "evaluation_run": selected_evaluation["run"],
        "index_directory": f".artifacts/webtest-index/{release}",
    }
    copy_indexes(task, previous, candidate, ready)
    write_json(pointer_out, candidate)
    print(release, "installed with verified indexes", flush=True)


if __name__ == "__main__":
    main()
