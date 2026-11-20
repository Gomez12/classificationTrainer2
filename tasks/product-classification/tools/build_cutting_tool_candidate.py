"""Seal the independently measured cutting-tool route over the tool-drive package."""

from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from build_machine_candidate import ROOT, TASK, change_once
from build_standard_candidate import bundle_source
from build_tool_drive_candidate import RELEASE as BASE, build as build_drives
from framework.methodology.state import digest, read_json
from framework.release_management.releases import install, seal, verify


SESSION = "teacher-broad-20261119"
EXPERIMENT = f"{SESSION}-87"
RELEASE = "v0.4.12-cutting-tool-rc.1"
TEST = TASK / "experiments/candidates/standard-evidence/test_structured_cutting_tool.py"
MODULE = "structured_cutting_tool"
DEPENDENCIES = {
    "explicit_review": ("product_names",),
    "product_names": (),
    "technical_retrieval": ("product_names",),
    "typed_standard_gate": ("explicit_review", "product_names", "role_retrieval",
                            "standard_evidence", "technical_retrieval"),
}


def build():
    config = read_json(TASK / "experiments/configs" / f"{EXPERIMENT}.json")
    evaluation = read_json(TASK / "experiments/evaluations" / f"{SESSION}.json")
    measurement = next(row for row in evaluation["rounds"] if row["round"] == config["round"])
    if measurement["status"] != "measured" or not measurement.get("teacher_review"):
        raise ValueError("The cutter route requires a completed Teacher review")
    base = ROOT / ".artifacts/releases/product-classification" / BASE
    if not base.is_dir():
        base = build_drives()
    manifest = verify(base)
    base_hash = digest(base / "manifest.json")
    if base_hash != measurement["standalone_bundle"]["manifest_sha256"]:
        raise ValueError("The base package differs from the confirmed runtime")
    converted = {}
    for name, imports in {**DEPENDENCIES, MODULE: tuple(DEPENDENCIES)}.items():
        source = TASK / "tools" / f"{name}.py"
        if digest(source) != config["implementations"][source.relative_to(TASK).as_posix()]:
            raise ValueError(f"Source differs from the confirmed route: {name}")
        converted[name] = bundle_source(source, imports)

    with TemporaryDirectory(dir=ROOT / ".artifacts") as scratch:
        bundle = Path(scratch) / RELEASE
        shutil.copytree(base, bundle, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        runtime = bundle / "runtime"
        for name in DEPENDENCIES:
            if (runtime / f"{name}.py").read_text() != converted[name]:
                raise ValueError(f"Installed cutter dependency differs from measured source: {name}")
        (runtime / f"{MODULE}.py").write_text(converted[MODULE])
        classifier = runtime / "classifier.py"
        imported = "from .structured_tool_drive import StructuredToolDrive\n"
        text = change_once(classifier.read_text(), imported,
                           imported + "from .structured_cutting_tool import StructuredCuttingTool\n")
        init = '        self.structured_tool_drive = StructuredToolDrive(self.catalog) if self.method == "semantic-fusion" else None\n'
        text = change_once(text, init, init +
                           '        self.structured_cutting_tool = StructuredCuttingTool(self.catalog) if self.method == "semantic-fusion" else None\n')
        slot = '                ("structured_tool_drive", lambda: self.structured_tool_drive.choose(product)),\n'
        classifier.write_text(change_once(text, slot, slot +
                              '                ("structured_cutting_tool", lambda: self.structured_cutting_tool.choose(product)),\n'))
        shutil.copy2(TEST, bundle / "tests")
        readme = bundle / "README.md"
        readme.write_text("# Experimental cutting-tool candidate\n\n"
                          "The runtime uses corroborated DIN, material, coolant and included-angle information "
                          "for single twist drills and countersinks. Other articles continue through the established "
                          "runtime and pinned LFM3 model.\n\n" + readme.read_text())
        descriptor = {
            **manifest, "release_id": RELEASE, "status": "experimental", "base_release": BASE,
            "base_manifest_sha256": base_hash, "experiment": EXPERIMENT,
            "evaluation": {"session": SESSION, "scope": "Native twist drill, coolant and countersink confirmation"},
            "artifact_origins": {**manifest.get("artifact_origins", {}),
                f"runtime/{MODULE}.py": f"tools/{MODULE}.py",
                "runtime/classifier.py": "Sealed tool-drive runtime with the confirmed cutting-tool route",
                f"tests/{TEST.name}": TEST.relative_to(TASK).as_posix()},
        }
        seal(bundle, descriptor)
        return install(bundle, base.parent)


if __name__ == "__main__":
    print(build())
