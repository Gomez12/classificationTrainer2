"""Seal a rated recovery limited to the measured ball-bearing hinge scope."""

from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from build_machine_candidate import change_once
from framework.methodology.state import ROOT, digest, read_json
from framework.release_management.releases import install, seal, verify


TASK = ROOT / "tasks/product-classification"
SESSION = "teacher-five-minute-20261121"
RELEASE = "v0.4.42-rated-bearing-hinge-rc.1"
TEST = TASK / "experiments/candidates/hardware-operator/test_hardware_bearing_scope.py"


def build():
    archive = read_json(TASK / f"experiments/evaluations/{SESSION}.json")
    review = next(row for row in archive["rounds"] if row["round"] == 53)
    if review["status"] != "measured" or not review.get("teacher_review"):
        raise ValueError("The held-out branch comparison must be reviewed")
    descriptor = review["challenger_bundle"]
    base = ROOT / descriptor["path"]
    manifest = verify(base)
    fingerprint = digest(base / "manifest.json")
    if fingerprint != descriptor["manifest_sha256"]:
        raise ValueError("The held-out predecessor changed")
    with TemporaryDirectory(dir=ROOT / ".artifacts") as temporary:
        bundle = Path(temporary) / RELEASE
        shutil.copytree(base, bundle, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        classifier = bundle / "runtime/classifier.py"
        classifier.write_text(change_once(classifier.read_text(), "ScopedCertifiedHardware(self.catalog)",
                                          "ScopedCertifiedHardware(self.catalog, bearings_only=True)"))
        scope = bundle / "runtime/hardware_claim_scope.py"
        text = change_once(scope.read_text(), "    def __init__(self, catalog):\n",
                           "    def __init__(self, catalog, bearings_only=False):\n"
                           "        self.bearings_only = bearings_only\n")
        scope.write_text(change_once(text, "        if leaf is None:\n",
                    "        if leaf is None or (self.bearings_only and leaf not in self.options_for_hinges):\n"))
        test = bundle / "tests" / TEST.name
        shutil.copyfile(TEST, test)
        for path in (classifier, scope, test):
            compile(path.read_bytes(), str(path), "exec")
        seal(bundle, {**manifest, "release_id": RELEASE, "status": "experimental",
                      "base_release": manifest["release_id"], "base_manifest_sha256": fingerprint,
                      "experiment": f"{SESSION}-54",
                      "evaluation": {"session": SESSION, "scope": "Offered rated ball-bearing hinges"},
                      "artifact_origins": {**manifest.get("artifact_origins", {}),
                          "runtime/classifier.py": "Enable only rated ball-bearing recovery after semantic review",
                          "runtime/hardware_claim_scope.py": "Restrict accepted catalog leaves to verified hinge variants",
                          f"tests/{TEST.name}": TEST.relative_to(TASK).as_posix()}})
        return install(bundle, base.parent)


if __name__ == "__main__":
    print(build())
