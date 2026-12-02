"""Launch the verified local ETIM candidate with its recorded inference policy."""

from hashlib import file_digest
import json
import os
import sys
from pathlib import Path

TASK = Path(__file__).resolve().parents[1]


def checksum(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def task_path(relative):
    path = (TASK / relative).resolve()
    if not path.is_relative_to(TASK):
        raise ValueError(f"Artifact path escapes the task directory: {relative}")
    return path


def verify_bundle(bundle, pointer):
    manifest_path = bundle / "manifest.json"
    if checksum(manifest_path) != pointer["manifest_sha256"]:
        raise ValueError("The local candidate manifest differs from its published pointer")
    manifest = json.loads(manifest_path.read_text())
    if manifest["release_id"] != pointer["release_id"]:
        raise ValueError("The candidate release ID differs from its published pointer")
    actual = {}
    for path in bundle.rglob("*"):
        relative = path.relative_to(bundle)
        if path.is_symlink():
            raise ValueError(f"Unexpected release symlink: {relative}")
        if path.is_file() and not path.name.startswith(".") and "__pycache__" not in relative.parts:
            if path != manifest_path:
                actual[relative.as_posix()] = checksum(path)
    expected = {name: artifact["sha256"] for name, artifact in manifest["artifacts"].items()}
    if actual != expected:
        raise ValueError("Bundle inventory differs from the sealed manifest")
    return manifest


def main():
    pointer = json.loads(task_path(os.environ.get("ETIM_CANDIDATE", "deliverables/candidate.json")).read_text())
    bundle = task_path(pointer["installed_path"])
    manifest = verify_bundle(bundle, pointer)
    settings = json.loads((bundle / "resources/inference-policy.json").read_text())
    reference = bundle / "model/reference.json"
    model = task_path(manifest["models"][0]["download_path"])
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
    if settings.get("reuse_dense_index"):
        args.extend(("--dense-index-directory", str(task_path(pointer["index_directory"])),
                     "--candidate-manifest", pointer["manifest_sha256"]))
    feature = bundle / "model/feature_adapter"
    if feature.is_dir():
        args.extend(("--feature-adapter", str(feature)))
    if witness := settings.get("feature_witness"):
        args.extend(("--feature-witness", str(bundle / "model/feature_witness"),
                     "--feature-witness-margin", str(witness["margin"])))
    names = bundle / "resources/german-class-names.tsv"
    if names.is_file():
        args.extend(("--german-class-names", str(names)))
    roles = bundle / "resources/class-roles.tsv"
    if roles.is_file():
        args.extend(("--class-roles", str(roles)))
    native_roles = bundle / "resources/native-pdf-roles.tsv"
    if native_roles.is_file():
        args.extend(("--native-pdf-roles", str(native_roles)))
    if "class_limit" in settings:
        args.extend(("--class-limit", str(settings["class_limit"])))
    if "rerank_prefix" in settings:
        args.extend(("--rerank-adapter", str(bundle / "model/reranker"),
                     "--rerank-prefix", str(settings["rerank_prefix"]),
                     "--rerank-prior", str(settings["rerank_prior"])))
    if settings.get("rerank_locale"):
        args.extend(("--rerank-locale", settings["rerank_locale"]))
    if verifier := settings.get("class_verifier"):
        args.extend(("--class-verifier", str(bundle / "model/verifier"),
                     "--verifier-width", str(verifier["width"]), "--verifier-weight", str(verifier["weight"])))
    if settings.get("epbd_verifier"):
        args.extend(("--epbd-verifier", str(bundle / "model/epbd_verifier")))
    if hrv := settings.get("epbd_hrv"):
        args.extend(("--epbd-hrv-verifier", str(bundle / "model/hrv_verifier"),
                     "--epbd-hrv-margin", str(hrv["margin"]),
                     "--epbd-hrv-prompt", hrv.get("prompt", "catalog")))
        if hrv.get("bypass_feature"):
            args.append("--epbd-hrv-bypass-feature")
        if hrv.get("legacy_motor_feature"):
            args.append("--epbd-hrv-legacy-motor-feature")
        if profile := hrv.get("profile"):
            args.extend(("--epbd-hrv-profile", json.dumps(profile)))
    if settings.get("expanded_numeric"):
        args.append("--expanded-numeric")
    if evidence := settings.get("feature_evidence"):
        args.extend(("--feature-evidence", evidence))
    if settings.get("epbd_fields"):
        args.append("--epbd-fields")
    env = {**os.environ, "PYTHONPATH": f"{bundle}{os.pathsep}{os.environ.get('PYTHONPATH', '')}"}
    os.execve(sys.executable, args, env)


if __name__ == "__main__":
    main()
