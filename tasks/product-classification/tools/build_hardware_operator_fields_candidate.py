"""Seal the rated hardware recovery with explicit operation scope."""

from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from build_machine_candidate import change_once
from framework.methodology.state import ROOT, digest, read_json
from framework.release_management.releases import install, seal, verify


TASK = ROOT / "tasks/product-classification"
SESSION = "teacher-five-minute-20261121"
RELEASE = "v0.4.41-hardware-operation-evidence-rc.1"
SOURCE = TASK / "tools/hardware_operator_fields.py"
TEST = TASK / "experiments/candidates/hardware-operator/test_hardware_operator_fields.py"


def build():
    archive = read_json(TASK / f"experiments/evaluations/{SESSION}.json")
    review = next(row for row in archive["rounds"] if row["round"] == 50)
    if review["status"] != "measured" or not review.get("teacher_review"):
        raise ValueError("The reviewed field evidence is required")
    descriptor = review["challenger_bundle"]
    base = ROOT / descriptor["path"]
    manifest = verify(base)
    checksum = digest(base / "manifest.json")
    if checksum != descriptor["manifest_sha256"]:
        raise ValueError("The measured predecessor changed")
    with TemporaryDirectory(dir=ROOT / ".artifacts") as temporary:
        bundle = Path(temporary) / RELEASE
        shutil.copytree(base, bundle, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        operator = bundle / "runtime" / SOURCE.name
        text = SOURCE.read_text()
        for module in ("hardware_operator_choice", "product_names"):
            text = change_once(text, f"from {module} import", f"from .{module} import")
        operator.write_text(text)
        scope = bundle / "runtime/hardware_claim_scope.py"
        text = change_once(scope.read_text(), "from .hardware_operator_choice import competing_operators",
                           "from .hardware_operator_choice import competing_operators\n"
                           "from .hardware_operator_fields import supports_mechanical_operation")
        scope.write_text(change_once(text, "def profile_is_clear(fields):\n",
                                     "def profile_is_clear(fields):\n"
                                     "    if not supports_mechanical_operation(fields):\n"
                                     "        return False\n"))
        test = bundle / "tests" / TEST.name
        shutil.copyfile(TEST, test)
        for path in (scope, operator, test):
            compile(path.read_bytes(), str(path), "exec")
        seal(bundle, {**manifest, "release_id": RELEASE, "status": "experimental",
                      "base_release": manifest["release_id"], "base_manifest_sha256": checksum,
                      "experiment": f"{SESSION}-51",
                      "evaluation": {"session": SESSION, "scope": "Certified mechanical operation evidence"},
                      "artifact_origins": {**manifest.get("artifact_origins", {}),
                          f"runtime/{SOURCE.name}": SOURCE.relative_to(TASK).as_posix(),
                          "runtime/hardware_claim_scope.py": "Require coherent declared mechanical operation",
                          f"tests/{TEST.name}": TEST.relative_to(TASK).as_posix()}})
        return install(bundle, base.parent)


if __name__ == "__main__":
    print(build())
