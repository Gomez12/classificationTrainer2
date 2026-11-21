"""Seal the experimental scope for certified hardware after semantic review."""

from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from build_machine_candidate import change_once
from framework.methodology.state import ROOT, digest
from framework.release_management.releases import install, seal, verify


TASK = ROOT / "tasks/product-classification"
SESSION = "teacher-ten-hour-20261120"
BASE = "v0.4.29-confirmed-legacy-evidence-rc.1"
BASE_SHA256 = "088185558dbc0589dc5d8f3202237619bece88446c776f8deb6c582b516de8d2"
RELEASE = "v0.4.30-certified-hardware-rc.1"
SOURCE = TASK / "tools/certified_hardware.py"
TEST = TASK / "experiments/candidates/certified-hardware/test_certified_hardware.py"


def build():
    parent = ROOT / ".artifacts/releases/product-classification"
    base = parent / BASE
    manifest = verify(base)
    if digest(base / "manifest.json") != BASE_SHA256:
        raise ValueError("The reviewed base release changed")
    with TemporaryDirectory(dir=ROOT / ".artifacts") as temporary:
        bundle = Path(temporary) / RELEASE
        shutil.copytree(base, bundle, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        runtime = bundle / "runtime"
        (runtime / "certified_hardware.py").write_text(change_once(
            SOURCE.read_text(), "from product_names import", "from .product_names import"))
        classifier = runtime / "classifier.py"
        text = change_once(classifier.read_text(), "from .article_context_options import ArticleContextOptions",
                           "from .article_context_options import ArticleContextOptions\n"
                           "from .certified_hardware import CertifiedHardware")
        text = change_once(text, '        self.method = method or self.config["method"]\n',
                           '        self.method = method or self.config["method"]\n'
                           '        self.certified_hardware = CertifiedHardware(self.catalog) if self.method == "semantic-fusion" else None\n')
        text = change_once(text,
                           '                if choice == ABSTAIN:\n'
                           '                    return outcome("needs_review", "no_supported_candidate")\n'
                           '                if margin < self.config["minimum_model_margin"]:\n'
                           '                    return outcome("needs_review", "ambiguous_product")\n',
                           '                if choice == ABSTAIN or margin < self.config["minimum_model_margin"]:\n'
                           '                    if self.certified_hardware:\n'
                           '                        certified = self.certified_hardware.choose(product)\n'
                           '                        if certified in diagnostics["candidates"]:\n'
                           '                            language = self.catalog.language(requested, certified)\n'
                           '                            if language is not None:\n'
                           '                                diagnostics["certified_hardware"] = certified\n'
                           '                                return outcome("classified", detail=self.catalog.result(certified, language))\n'
                           '                    reason = "no_supported_candidate" if choice == ABSTAIN else "ambiguous_product"\n'
                           '                    return outcome("needs_review", reason)\n')
        classifier.write_text(text)
        shutil.copyfile(TEST, bundle / "tests" / TEST.name)
        seal(bundle, {**manifest, "release_id": RELEASE, "status": "experimental",
                      "base_release": BASE, "base_manifest_sha256": BASE_SHA256,
                      "experiment": f"{SESSION}-44",
                      "evaluation": {"session": SESSION, "round": 44, "scope": "Certified hardware review recovery"},
                      "artifact_origins": {**manifest.get("artifact_origins", {}),
                           "runtime/certified_hardware.py": SOURCE.relative_to(TASK).as_posix(),
                           "runtime/classifier.py": "Offered catalog paths with explicit hardware role and rating",
                           f"tests/{TEST.name}": TEST.relative_to(TASK).as_posix()}})
        return install(bundle, parent)


if __name__ == "__main__":
    print(build())
