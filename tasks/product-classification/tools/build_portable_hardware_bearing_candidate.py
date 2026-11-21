"""Seal an updated regression suite over the identical measured hinge runtime."""

from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from framework.methodology.state import ROOT, digest, read_json
from framework.release_management.releases import install, seal, verify


TASK = ROOT / "tasks/product-classification"
SESSION = "teacher-five-minute-20261121"
RELEASE = "v0.4.43-portable-bearing-hinge-rc.1"
TEST = TASK / "experiments/candidates/hardware-operator/test_certified_hardware.py"
INVENTORY_TEST = f"tests/{TEST.name}"


def build():
    archive = read_json(TASK / f"experiments/evaluations/{SESSION}.json")
    runs = {row["round"]: row for row in archive["rounds"]}
    failed, measured = runs[56], runs[55]
    if failed["status"] != "interrupted" or not failed.get("teacher_review") or measured["status"] != "measured":
        raise ValueError("The reviewed portability failure and matched predecessor are required")
    descriptor = measured["challenger_bundle"]
    base = ROOT / descriptor["path"]
    manifest = verify(base)
    fingerprint = digest(base / "manifest.json")
    if (fingerprint != descriptor["manifest_sha256"]
            or fingerprint != failed["challenger"]["manifest_sha256"]):
        raise ValueError("The tested predecessor changed")
    with TemporaryDirectory(dir=ROOT / ".artifacts") as temporary:
        bundle = Path(temporary) / RELEASE
        shutil.copytree(base, bundle, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        compile(TEST.read_bytes(), str(TEST), "exec")
        shutil.copyfile(TEST, bundle / INVENTORY_TEST)
        seal(bundle, {**manifest, "release_id": RELEASE, "status": "experimental",
                      "base_release": manifest["release_id"], "base_manifest_sha256": fingerprint,
                      "experiment": f"{SESSION}-57",
                      "evaluation": {"session": SESSION, "scope": "Identical hinge runtime with the scoped unit suite"},
                      "artifact_origins": {**manifest.get("artifact_origins", {}),
                                           INVENTORY_TEST: TEST.relative_to(TASK).as_posix()}})
        updated = verify(bundle)
        before, after = manifest["artifacts"], updated["artifacts"]
        difference = {key for key in before.keys() | after.keys()
                      if before.get(key, {}).get("sha256") != after.get(key, {}).get("sha256")}
        if difference != {INVENTORY_TEST}:
            raise ValueError("The updated bundle changed an artifact outside its scoped test")
        return install(bundle, base.parent)


if __name__ == "__main__":
    print(build())
