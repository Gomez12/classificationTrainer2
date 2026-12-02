"""Create an immutable local manifest for a measured translation checkpoint."""

import argparse
from importlib.metadata import distributions, version
from pathlib import Path

from framework.methodology.state import ROOT, digest, read_json, write_json


TASK = ROOT / "tasks/translation"
SESSION = TASK / "assets/sessions/teacher-translation-5h-20261202"
INITIAL = TASK / "assets/sessions/teacher-translation-30m-20261202"
AGENT = TASK / "deliverables/agenttrained"


def relative(path):
    return path.relative_to(TASK).as_posix()


def dependencies():
    package_root = TASK / "assets/python"
    result = {name: version(name) for name in ("torch", "jsonschema")}
    for name in ("transformers", "accelerate", "peft"):
        packages = distributions(path=[str(package_root / f"teacher-{name}")])
        release = next(package for package in packages if package.metadata["Name"].lower() == name)
        result[name] = release.version
    return result


def bundle_manifest(name):
    identifier = {"stage": name, "status": "experimental"}
    if name == "expanded":
        run = INITIAL / "expanded.json"
    else:
        run = SESSION / f"{name}.json"
    evaluation_run = run
    receipt = read_json(evaluation_run)
    training = receipt["training"]
    if not training:
        run = SESSION / f'{receipt["parent"]}.json'
        trained = read_json(run)
        training = trained["training"]
        if trained["model"] != receipt["model"]:
            raise ValueError("Confirmation and training models differ")
    configs = TASK / "experiments/configs"
    config = next((model for file in configs.glob("lfm3-*.json")
                   if (model := read_json(file))["id"] == receipt["model"]), None)
    if config is None:
        raise ValueError("No model configuration for the measured checkpoint")
    entries = {
        "model": {"path": relative(ROOT / config["download_path"]), "files": config["files"]},
        "adapter": {"path": relative(ROOT / training["checkpoint"]), "files": training["files"]},
    }
    for entry in entries.values():
        for name, expected in entry["files"].items():
            if digest(TASK / entry["path"] / name) != expected:
                raise ValueError(f"Changed artifact: {name}")
    assets = sorted(
        [*AGENT.glob("runtime/*.py"), *AGENT.glob("schemas/*.json"),
         TASK / "deliverables/Cliscript/translate"]
    )
    manifest = {
        **identifier, **entries,
        "model_id": config["id"], "evaluation_max_new_tokens": 140,
        "list_min_new_tokens": 80,
        "evaluation_receipt": relative(evaluation_run), "evaluation_sha256": digest(evaluation_run),
        "training_receipt": relative(run), "training_sha256": digest(run),
        "invocation": ["deliverables/Cliscript/translate", "--bundle"],
        "implementation": {relative(path): digest(path) for path in assets},
        "dependencies": dependencies(),
        "task_version": "0.1.0",
        "framework_version": read_json(TASK / "TASK_STATE.json")["framework_version"],
    }
    format_receipt = SESSION / "final-format-transfer.json"
    if name == "final-confirmation" and format_receipt.is_file():
        formatting = read_json(format_receipt)
        if formatting["parent"] != receipt["parent"] or formatting["model"] != receipt["model"]:
            raise ValueError("The multiline diagnostic uses a different model or checkpoint")
        manifest["list_evaluation_receipt"] = relative(format_receipt)
        manifest["list_evaluation_sha256"] = digest(format_receipt)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage")
    args = parser.parse_args()
    if not args.stage.replace("-", "").isalnum():
        raise ValueError("Specify a measured stage name")
    path = AGENT / "model" / f"{args.stage}.json"
    if path.exists():
        raise ValueError(f"Bundle already exists: {path}")
    manifest = bundle_manifest(args.stage)
    manifest["invocation"].append(relative(path))
    write_json(path, manifest)
    print(path)


if __name__ == "__main__":
    main()
