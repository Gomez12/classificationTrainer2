"""Seal the sold-variant claim check over the certified hardware candidate."""

from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from build_certified_hardware_candidate import RELEASE as BASE
from build_machine_candidate import change_once
from framework.methodology.state import ROOT, digest
from framework.release_management.releases import install, seal, verify


TASK = ROOT / "tasks/product-classification"
SESSION = "teacher-ten-hour-20261120"
RELEASE = "v0.4.31-hardware-claim-scope-rc.1"
SOURCE = TASK / "tools/hardware_claim_scope.py"
TEST = TASK / "experiments/candidates/certified-hardware/test_hardware_claim_scope.py"


def build():
    parent = ROOT / ".artifacts/releases/product-classification"
    base = parent / BASE
    manifest = verify(base)
    fingerprint = digest(base / "manifest.json")
    if fingerprint != "2c8f394149e051c1de41535d2ebff16b99c0c8f058159c1254dbf6984efa9939":
        raise ValueError("The measured certified hardware base changed")
    with TemporaryDirectory(dir=ROOT / ".artifacts") as temporary:
        bundle = Path(temporary) / RELEASE
        shutil.copytree(base, bundle, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        runtime = bundle / "runtime"
        source = SOURCE.read_text()
        for module in ("certified_hardware", "product_names"):
            source = change_once(source, f"from {module} import", f"from .{module} import")
        (runtime / "hardware_claim_scope.py").write_text(source)
        classifier = runtime / "classifier.py"
        text = change_once(classifier.read_text(),
                           "from .certified_hardware import CertifiedHardware",
                           "from .hardware_claim_scope import ScopedCertifiedHardware")
        classifier.write_text(change_once(text, "CertifiedHardware(self.catalog)", "ScopedCertifiedHardware(self.catalog)"))
        shutil.copyfile(TEST, bundle / "tests" / TEST.name)
        seal(bundle, {**manifest, "release_id": RELEASE, "status": "experimental",
                      "base_release": BASE, "base_manifest_sha256": fingerprint, "experiment": f"{SESSION}-48",
                      "evaluation": {"session": SESSION, "round": 48, "scope": "Sold-variant hardware claim consistency"},
                      "artifact_origins": {**manifest.get("artifact_origins", {}),
                           "runtime/hardware_claim_scope.py": SOURCE.relative_to(TASK).as_posix(),
                           "runtime/classifier.py": "Permit hardware recovery only for coherent sold-variant claims",
                           f"tests/{TEST.name}": TEST.relative_to(TASK).as_posix()}})
        return install(bundle, parent)


if __name__ == "__main__":
    print(build())
