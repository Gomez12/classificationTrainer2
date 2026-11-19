"""Build the sealed standalone candidate with the reviewed machine resolver."""

from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from build_tabular_candidate import build as build_native
from framework.methodology.state import ROOT, digest, read_json
from framework.release_management.releases import install, seal, verify


TASK = Path(__file__).resolve().parents[1]
SESSION = "teacher-multisource-20261119"
RELEASE = "v0.4.5-machine-rc.1"
RUN = f"{SESSION}-18"
SOURCE_FILES = ("product_names.py", "machine_evidence.py")
TEST = TASK / "experiments/candidates/machine-evidence/test_machine_evidence.py"


def change_once(source, original, new):
    if source.count(original) != 1:
        raise ValueError("Unexpected base input for the machine resolver")
    return source.replace(original, new)


def build():
    config = read_json(TASK / "experiments/configs" / f"{RUN}.json")
    test_file = TEST.relative_to(TASK).as_posix()
    for name in SOURCE_FILES:
        filename = f"tools/{name}"
        if digest(TASK / filename) != config["implementations"][filename]:
            raise ValueError(f"The frozen machine implementation differs from {RUN}: {filename}")
    base = build_native()
    manifest = verify(base)
    with TemporaryDirectory(dir=ROOT / ".artifacts") as scratch:
        bundle = Path(scratch) / RELEASE
        shutil.copytree(base, bundle, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        runtime = bundle / "runtime"
        shutil.copy2(TASK / "tools/product_names.py", runtime)
        machine = (TASK / "tools/machine_evidence.py").read_text()
        (runtime / "machine_evidence.py").write_text(change_once(
            machine, "from product_names import named_fields", "from .product_names import named_fields"
        ))
        shutil.copy2(TEST, bundle / "tests")
        classifier_path = runtime / "classifier.py"
        classifier = classifier_path.read_text()
        classifier = change_once(classifier, "from .ingest import LANGUAGE_TAG\n",
                                 "from .ingest import LANGUAGE_TAG\nfrom .machine_evidence import MachineEvidence\n")
        classifier = change_once(classifier, "        self.method = method or self.config[\"method\"]\n",
                                 "        self.method = method or self.config[\"method\"]\n"
                                 "        self.machine_evidence = MachineEvidence(self.catalog) if self.method == \"semantic-fusion\" else None\n")
        classifier = change_once(classifier, "            for name, resolver in (\n",
                                 "            for name, resolver in (\n"
                                 "                (\"machine\", lambda: self.machine_evidence.choose(product)),\n")
        classifier_path.write_text(classifier)
        readme = bundle / "README.md"
        readme.write_text(
            "# Experimental machine evidence candidate\n\n"
            "The resolver checks consistent sold-machine names and explicit power evidence against the "
            "pinned taxonomy. Unresolved cases use the existing local classification pipeline.\n\n"
            + readme.read_text()
        )
        descriptor = {
            **manifest, "release_id": RELEASE, "status": "experimental",
            "base_release": manifest["release_id"], "base_manifest_sha256": digest(base / "manifest.json"),
            "experiment": RUN, "evaluation": {"scope": "Disjoint machine confirmation and native regressions", "session": SESSION},
            "artifact_origins": {**manifest.get("artifact_origins", {}),
                **{f"runtime/{name}": f"tools/{name}" for name in SOURCE_FILES},
                "runtime/classifier.py": "Existing schema-validated classifier with the guarded machine resolver",
                f"tests/{TEST.name}": test_file},
        }
        seal(bundle, descriptor)
        return install(bundle, base.parent)


if __name__ == "__main__":
    print(build())
