"""Package the measured machine-tap route over the sealed fastener candidate."""

from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from build_machine_candidate import ROOT, TASK, change_once
from build_standard_candidate import bundle_source
from build_typed_standard_candidate import RELEASE as BASE_RELEASE, build as build_fasteners
from framework.methodology.state import digest, read_json
from framework.release_management.releases import install, seal, verify


SESSION = "teacher-broad-20261119"
EXPERIMENT = f"{SESSION}-71"
RELEASE = "v0.4.10-typed-tap-rc.1"
TEST = TASK / "experiments/candidates/standard-evidence/test_typed_machine_tap.py"
IMPORTS = {"typed_machine_tap": ("explicit_review", "product_names"),
           "explicit_review": ("product_names",), "product_names": ()}


def build():
    config = read_json(TASK / "experiments/configs" / f"{EXPERIMENT}.json")
    evaluation = read_json(TASK / "experiments/evaluations" / f"{SESSION}.json")
    run = next(row for row in evaluation["rounds"] if row["round"] == config["round"])
    if run["status"] != "measured" or not run.get("teacher_review"):
        raise ValueError("The typed tap route needs a completed Teacher review")
    base = ROOT / ".artifacts/releases/product-classification" / BASE_RELEASE
    if not base.is_dir():
        base = build_fasteners()
    manifest = verify(base)
    base_decision = read_json(TASK / "experiments/release-decisions" / f"{BASE_RELEASE}.json")
    base_hash = digest(base / "manifest.json")
    if base_hash != base_decision["manifest_sha256"]:
        raise ValueError("The fastener package differs from the measured base")
    sources = {}
    for name, dependencies in IMPORTS.items():
        source = TASK / "tools" / f"{name}.py"
        if digest(source) != config["implementations"][source.relative_to(TASK).as_posix()]:
            raise ValueError(f"Source differs from the measured tap route: {name}")
        sources[name] = bundle_source(source, dependencies)

    with TemporaryDirectory(dir=ROOT / ".artifacts") as scratch:
        bundle = Path(scratch) / RELEASE
        shutil.copytree(base, bundle, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        runtime = bundle / "runtime"
        for name in ("explicit_review", "product_names"):
            if (runtime / f"{name}.py").read_text() != sources[name]:
                raise ValueError(f"Base package differs from the measured tap dependency: {name}")
        (runtime / "typed_machine_tap.py").write_text(sources["typed_machine_tap"])
        classifier = runtime / "classifier.py"
        imported = "from .structured_standard import StructuredStandard\n"
        text = change_once(classifier.read_text(), imported, imported + "from .typed_machine_tap import TypedMachineTap\n")
        init = '        self.structured_standard = StructuredStandard(self.catalog) if self.method == "semantic-fusion" else None\n'
        text = change_once(text, init, init +
                           '        self.typed_machine_tap = TypedMachineTap(self.catalog) if self.method == "semantic-fusion" else None\n')
        slot = '                ("structured_standard", lambda: self.structured_standard.choose(product)),\n'
        classifier.write_text(change_once(text, slot, slot +
                              '                ("typed_machine_tap", lambda: self.typed_machine_tap.choose(product)),\n'))
        shutil.copy2(TEST, bundle / "tests")
        readme = bundle / "README.md"
        readme.write_text("# Experimental typed machine-tap candidate\n\n"
                          "For single machine taps, the runtime checks declared hole applicability, thread type "
                          "and direction against the catalog. Existing evidence and the pinned LFM3 model handle "
                          "products outside that scope.\n\n" + readme.read_text())
        descriptor = {
            **manifest, "release_id": RELEASE, "status": "experimental", "base_release": BASE_RELEASE,
            "base_manifest_sha256": base_hash, "experiment": EXPERIMENT,
            "evaluation": {"session": SESSION, "scope": "Typed machine taps with fastener and multilingual regression"},
            "artifact_origins": {**manifest.get("artifact_origins", {}),
                "runtime/typed_machine_tap.py": "tools/typed_machine_tap.py",
                "runtime/classifier.py": "Sealed typed fastener package with the measured tap route",
                f"tests/{TEST.name}": TEST.relative_to(TASK).as_posix()},
        }
        seal(bundle, descriptor)
        return install(bundle, base.parent)


if __name__ == "__main__":
    print(build())
