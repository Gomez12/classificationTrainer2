"""Seal a scoped multilingual workwear candidate over the retained release."""

from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from build_machine_candidate import ROOT, TASK, change_once
from build_standard_candidate import build as build_standard, bundle_source
from framework.methodology.state import digest, read_json
from framework.release_management.releases import install, seal, verify


RELEASE = "v0.4.8-workwear-rc.1"
SESSION = "teacher-broad-20261119"
RUN = f"{SESSION}-22"
TOOLS = TASK / "tools"


def build():
    experiment = read_json(TASK / "experiments/configs" / f"{RUN}.json")
    dependencies = {"localized_workwear.py": ("explicit_review", "textile_search"),
                    "explicit_review.py": ("product_names",)}
    for dependency in (*dependencies, "textile_search.py", "product_names.py"):
        path = TOOLS / dependency
        if digest(path) != experiment["implementations"][path.relative_to(TASK).as_posix()]:
            raise ValueError(f"Source differs from the measured workwear policy: {dependency}")
    base = ROOT / ".artifacts/releases/product-classification" / experiment["bundle"]
    if not base.is_dir():
        base = build_standard()
    manifest = verify(base)
    with TemporaryDirectory(dir=ROOT / ".artifacts") as scratch:
        bundle = Path(scratch) / RELEASE
        shutil.copytree(base, bundle, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        runtime = bundle / "runtime"
        for name in ("product_names.py", "textile_search.py"):
            if digest(runtime / name) != digest(TOOLS / name):
                raise ValueError(f"Installed runtime helper differs from the measured source: {name}")
        for filename, imports in dependencies.items():
            (runtime / filename).write_text(bundle_source(TOOLS / filename, imports))
        classifier = runtime / "classifier.py"
        code = change_once(classifier.read_text(), "from .ingest import LANGUAGE_TAG\n",
                           "from .ingest import LANGUAGE_TAG\nfrom .localized_workwear import LocalizedWorkwear\n")
        position = '        self.standard_evidence = StandardEvidence(self.catalog) if self.method == "semantic-fusion" else None\n'
        code = change_once(code, position, position +
                           '        self.localized_workwear = LocalizedWorkwear(self.catalog) if self.method == "semantic-fusion" else None\n')
        resolver = '                ("standard", lambda: self.standard_evidence.choose(product)),\n'
        code = change_once(code, resolver,
                           '                ("localized_workwear", lambda: self.localized_workwear.choose(product)),\n' + resolver)
        classifier.write_text(code)
        readme = bundle / "README.md"
        readme.write_text("# Experimental localized workwear candidate\n\n"
                          "Official workwear labels are issued when the supplied garment name and the complete fiber "
                          "composition have one corresponding catalog leaf. Ambiguous supply, conflicting composition "
                          "and unsupported specialist categories fall back to the regular runtime.\n\n" + readme.read_text())
        descriptor = {**manifest, "release_id": RELEASE, "status": "experimental", "base_release": manifest["release_id"],
                      "base_manifest_sha256": digest(base / "manifest.json"), "experiment": RUN,
                      "evaluation": {"session": SESSION, "scope": "Explicit multilingual workwear eligibility"},
                      "artifact_origins": {**manifest.get("artifact_origins", {}),
                          **{f"runtime/{name}": (TOOLS / name).relative_to(TASK).as_posix() for name in dependencies},
                          "runtime/classifier.py": "Sealed standard candidate with the measured scoped workwear resolver"}}
        seal(bundle, descriptor)
        return install(bundle, base.parent)


if __name__ == "__main__":
    print(build())
