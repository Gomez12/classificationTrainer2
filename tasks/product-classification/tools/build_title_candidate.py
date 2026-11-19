"""Build a sealed experimental package with machine and guarded title routes."""

from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from build_machine_candidate import ROOT, SESSION, TASK, build as build_machine, change_once
from framework.methodology.state import digest, read_json
from framework.release_management.releases import install, seal, verify


RELEASE = "v0.4.6-title-rc.1"
RUN = f"{SESSION}-26"
SOURCE = TASK / "tools/direct_title.py"
TEST = TASK / "experiments/candidates/guarded-title/test_guarded_title.py"


def build():
    config = read_json(TASK / "experiments/configs" / f"{RUN}.json")
    for filename in ("tools/direct_title.py", "tools/product_names.py"):
        if digest(TASK / filename) != config["implementations"][filename]:
            raise ValueError(f"The frozen title implementation differs from {RUN}: {filename}")
    base = build_machine()
    manifest = verify(base)
    with TemporaryDirectory(dir=ROOT / ".artifacts") as scratch:
        bundle = Path(scratch) / RELEASE
        shutil.copytree(base, bundle, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        runtime = bundle / "runtime"
        if digest(runtime / "product_names.py") != digest(TASK / "tools/product_names.py"):
            raise ValueError("Name parsing differs from the sealed machine release")
        (runtime / "direct_title.py").write_text(change_once(
            SOURCE.read_text(), "from product_names import named_fields, normalized_name",
            "from .product_names import named_fields, normalized_name",
        ))
        shutil.copy2(TEST, bundle / "tests")
        classifier_path = runtime / "classifier.py"
        classifier = classifier_path.read_text()
        classifier = change_once(classifier, "from .machine_evidence import MachineEvidence\n",
                                 "from .machine_evidence import MachineEvidence\nfrom .direct_title import DirectTitle\n")
        setup = '        self.machine_evidence = MachineEvidence(self.catalog) if self.method == "semantic-fusion" else None\n'
        classifier = change_once(classifier, setup, setup +
                                 '        self.direct_title = DirectTitle(self.catalog) if self.method == "semantic-fusion" else None\n')
        resolution = '                ("machine", lambda: self.machine_evidence.choose(product)),\n'
        classifier = change_once(classifier, resolution,
                                 '                ("title", lambda: self.direct_title.choose(product)),\n' + resolution)
        classifier_path.write_text(classifier)
        readme = bundle / "README.md"
        readme.write_text(
            "# Experimental corroborated article titles\n\n"
            "An explicit non-machine title can resolve a unique catalogue leaf when the sales description "
            "corroborates it and supplies no competing form or material. The verified machine route and "
            "the local model handle the remaining records.\n\n" + readme.read_text()
        )
        descriptor = {
            **manifest, "release_id": RELEASE, "status": "experimental",
            "base_release": manifest["release_id"], "base_manifest_sha256": digest(base / "manifest.json"),
            "experiment": RUN, "evaluation": {"scope": "Guarded title field confirmation and machine replay", "session": SESSION},
            "artifact_origins": {**manifest.get("artifact_origins", {}),
                "runtime/direct_title.py": SOURCE.relative_to(TASK).as_posix(),
                "runtime/classifier.py": "Standalone machine classifier with guarded title resolution",
                f"tests/{TEST.name}": TEST.relative_to(TASK).as_posix()},
        }
        seal(bundle, descriptor)
        return install(bundle, base.parent)


if __name__ == "__main__":
    print(build())
