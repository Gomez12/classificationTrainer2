"""Launch the verified local ETIM candidate with its recorded inference policy."""

from hashlib import file_digest
import json
import os
import sys

from framework.methodology.state import ROOT, read_json, task_path
from framework.release_management.releases import verify


def main():
    task = task_path("etimclassification")
    pointer = read_json(task / "deliverables/candidate.json")
    bundle = ROOT / pointer["installed_path"]
    with (bundle / "manifest.json").open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != pointer["manifest_sha256"]:
            raise ValueError("The local candidate manifest differs from its published pointer")
    manifest = verify(bundle)
    settings = json.loads((bundle / "resources/inference-policy.json").read_text())
    reference = bundle / "model/reference.json"
    model = ROOT / manifest["models"][0]["download_path"]
    catalogs = sorted((bundle / "resources/catalogs").glob("*/*.zip"))
    args = [sys.executable, "-m", "runtime.infer", *sys.argv[1:], "--catalog", *map(str, catalogs),
            "--model", str(model), "--model-reference", str(reference),
            "--adapter", str(bundle / "model/adapter"), "--search", settings["search"],
            "--class-margin", str(settings["class_margin"]), "--feature-margin", str(settings["feature_margin"]),
            "--class-unknown-bias", str(settings["class_unknown_bias"]), "--class-rank-prior",
            str(settings["class_rank_prior"])]
    dense = bundle / "model/retrieval_adapter"
    if dense.is_dir():
        args.extend(("--dense-adapter", str(dense)))
    feature = bundle / "model/feature_adapter"
    if feature.is_dir():
        args.extend(("--feature-adapter", str(feature)))
    env = {**os.environ, "PYTHONPATH": f"{bundle}{os.pathsep}{os.environ.get('PYTHONPATH', '')}"}
    os.execve(sys.executable, args, env)


if __name__ == "__main__":
    main()
