"""Seal a measured sold-variant claim policy over the certified hardware candidate."""

import argparse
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
LOCAL_RELEASE = "v0.4.33-local-hardware-claims-rc.1"
SOURCE = TASK / "tools/hardware_claim_scope.py"
TEST = TASK / "experiments/candidates/certified-hardware/test_hardware_claim_scope.py"
CONTEXT = TASK / "tools/hardware_claim_context.py"
CONTEXT_TEST = TASK / "experiments/candidates/certified-hardware/test_hardware_claim_context.py"


def build(local_claims=False):
    parent = ROOT / ".artifacts/releases/product-classification"
    base = parent / BASE
    manifest = verify(base)
    fingerprint = digest(base / "manifest.json")
    if fingerprint != "2c8f394149e051c1de41535d2ebff16b99c0c8f058159c1254dbf6984efa9939":
        raise ValueError("The measured certified hardware base changed")
    release = LOCAL_RELEASE if local_claims else RELEASE
    round_number = 49 if local_claims else 48
    scope = "Locally qualified article claims" if local_claims else "Sold-variant hardware claim consistency"
    with TemporaryDirectory(dir=ROOT / ".artifacts") as temporary:
        bundle = Path(temporary) / release
        shutil.copytree(base, bundle, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        runtime = bundle / "runtime"
        source = SOURCE.read_text()
        for module in ("certified_hardware", "product_names"):
            source = change_once(source, f"from {module} import", f"from .{module} import")
        additional = {}
        if local_claims:
            source = change_once(source, "from .product_names", "from .hardware_claim_context import linked_option\nfrom .product_names")
            source = change_once(source, "KEY_OR_KNOB.search(text) and OPTIONAL.search(text)",
                                 "linked_option(text, OPTIONAL, KEY_OR_KNOB)")
            source = change_once(source, "OPTIONAL.search(text) and RATING.search(text)",
                                 "linked_option(text, OPTIONAL, RATING)")
            shutil.copyfile(CONTEXT, runtime / CONTEXT.name)
            shutil.copyfile(CONTEXT_TEST, bundle / "tests" / CONTEXT_TEST.name)
            additional = {f"runtime/{CONTEXT.name}": CONTEXT.relative_to(TASK).as_posix(),
                          f"tests/{CONTEXT_TEST.name}": CONTEXT_TEST.relative_to(TASK).as_posix()}
        (runtime / "hardware_claim_scope.py").write_text(source)
        classifier = runtime / "classifier.py"
        text = change_once(classifier.read_text(),
                           "from .certified_hardware import CertifiedHardware",
                           "from .hardware_claim_scope import ScopedCertifiedHardware")
        classifier.write_text(change_once(text, "CertifiedHardware(self.catalog)", "ScopedCertifiedHardware(self.catalog)"))
        shutil.copyfile(TEST, bundle / "tests" / TEST.name)
        seal(bundle, {**manifest, "release_id": release, "status": "experimental",
                      "base_release": BASE, "base_manifest_sha256": fingerprint, "experiment": f"{SESSION}-{round_number}",
                      "evaluation": {"session": SESSION, "round": round_number, "scope": scope},
                      "artifact_origins": {**manifest.get("artifact_origins", {}),
                           "runtime/hardware_claim_scope.py": SOURCE.relative_to(TASK).as_posix(),
                           "runtime/classifier.py": "Permit hardware recovery only for coherent sold-variant claims",
                           f"tests/{TEST.name}": TEST.relative_to(TASK).as_posix(), **additional}})
        return install(bundle, parent)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-claims", action="store_true")
    print(build(parser.parse_args().local_claims))
