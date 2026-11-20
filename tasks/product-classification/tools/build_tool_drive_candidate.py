"""Seal the measured tool-drive route over the combined technical candidate."""

from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from build_machine_candidate import ROOT, TASK, change_once
from build_standard_candidate import bundle_source
from build_typed_machine_tap_candidate import RELEASE as BASE, build as build_taps
from framework.methodology.state import digest, read_json
from framework.release_management.releases import install, seal, verify


SESSION = "teacher-broad-20261119"
EXPERIMENT = f"{SESSION}-79"
RELEASE = "v0.4.11-tool-drive-rc.1"
TEST = TASK / "experiments/candidates/standard-evidence/test_structured_tool_drive.py"
IMPORTS = {"structured_tool_drive": ("explicit_review", "product_names"),
           "explicit_review": ("product_names",), "product_names": ()}


def build():
    config = read_json(TASK / "experiments/configs" / f"{EXPERIMENT}.json")
    evaluation = read_json(TASK / "experiments/evaluations" / f"{SESSION}.json")
    measurement = next(row for row in evaluation["rounds"] if row["round"] == config["round"])
    if measurement["status"] != "measured" or not measurement.get("teacher_review"):
        raise ValueError("The tool-drive measurement needs a completed Teacher review")
    base = ROOT / ".artifacts/releases/product-classification" / BASE
    if not base.is_dir():
        base = build_taps()
    manifest = verify(base)
    base_hash = digest(base / "manifest.json")
    if base_hash != measurement["standalone_bundle"]["manifest_sha256"]:
        raise ValueError("The parent package differs from the measured comparison")
    sources = {}
    for name, dependencies in IMPORTS.items():
        path = TASK / "tools" / f"{name}.py"
        if digest(path) != config["implementations"][path.relative_to(TASK).as_posix()]:
            raise ValueError(f"Source differs from the measured tool-drive route: {name}")
        sources[name] = bundle_source(path, dependencies)

    with TemporaryDirectory(dir=ROOT / ".artifacts") as scratch:
        bundle = Path(scratch) / RELEASE
        shutil.copytree(base, bundle, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        runtime = bundle / "runtime"
        for name in ("explicit_review", "product_names"):
            if (runtime / f"{name}.py").read_text() != sources[name]:
                raise ValueError(f"Installed toolkit dependency differs from measured source: {name}")
        (runtime / "structured_tool_drive.py").write_text(sources["structured_tool_drive"])
        classifier = runtime / "classifier.py"
        imported = "from .typed_machine_tap import TypedMachineTap\n"
        text = change_once(classifier.read_text(), imported,
                           imported + "from .structured_tool_drive import StructuredToolDrive\n")
        init = '        self.typed_machine_tap = TypedMachineTap(self.catalog) if self.method == "semantic-fusion" else None\n'
        text = change_once(text, init, init +
                           '        self.structured_tool_drive = StructuredToolDrive(self.catalog) if self.method == "semantic-fusion" else None\n')
        slot = '                ("typed_machine_tap", lambda: self.typed_machine_tap.choose(product)),\n'
        classifier.write_text(change_once(text, slot, slot +
                              '                ("structured_tool_drive", lambda: self.structured_tool_drive.choose(product)),\n'))
        shutil.copy2(TEST, bundle / "tests")
        readme = bundle / "README.md"
        readme.write_text("# Experimental typed screwdriver and socket candidate\n\n"
                          "Explicit tool role, attachment, working profile and certification can support a unique "
                          "bit or socket catalog leaf. Existing fastener, tap and LFM3 paths handle other inputs.\n\n"
                          + readme.read_text())
        descriptor = {
            **manifest, "release_id": RELEASE, "status": "experimental", "base_release": BASE,
            "base_manifest_sha256": base_hash, "experiment": EXPERIMENT,
            "evaluation": {"session": SESSION, "scope": "Catalog tool drives and technical regression"},
            "artifact_origins": {**manifest.get("artifact_origins", {}),
                "runtime/structured_tool_drive.py": "tools/structured_tool_drive.py",
                "runtime/classifier.py": "Sealed combined package with the measured tool-drive route",
                f"tests/{TEST.name}": TEST.relative_to(TASK).as_posix()},
        }
        seal(bundle, descriptor)
        return install(bundle, base.parent)


if __name__ == "__main__":
    print(build())
