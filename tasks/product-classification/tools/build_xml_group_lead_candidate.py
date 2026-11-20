"""Seal the group-variant fallback with protection for the current leading leaf."""

from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from build_machine_candidate import change_once
from build_xml_group_variant_candidate import RELEASE as BASE, build as build_group_variant
from framework.methodology.state import ROOT, digest, read_json
from framework.release_management.releases import install, seal, verify


TASK = Path(__file__).resolve().parents[1]
SESSION = "teacher-six-hour-20261120"
RUN = f"{SESSION}-49"
RELEASE = "v0.4.21-xml-group-lead-rc.1"
TEST = TASK / "experiments/candidates/dutch-table/test_xml_group_variant_lead.py"
OLD = """                        if supported == matches and any(path in supported for path, _ in original[:limit]):
                            return original[:limit]
"""
NEW = """                        if supported == matches and original[0][0] in supported:
                            focused = super().retrieve_product(product, limit)
                            if focused and focused[0][0] == original[0][0]:
                                return focused
                            return original[:limit]
"""


def build():
    config = read_json(TASK / "experiments/configs" / f"{RUN}.json")
    archive = read_json(TASK / "experiments/evaluations" / f"{SESSION}.json")
    measured = next(row for row in archive["rounds"] if row["round"] == config["round"])
    if measured["status"] != "measured" or not measured.get("teacher_review"):
        raise ValueError("The group lead guard requires completed and reviewed paired outcomes")
    base = ROOT / ".artifacts/releases/product-classification" / BASE
    if not base.is_dir():
        base = build_group_variant()
    manifest = verify(base)
    base_hash = digest(base / "manifest.json")
    if base_hash != config["challenger"]["manifest_sha256"]:
        raise ValueError("The group-variant package differs from the paired evidence")
    with TemporaryDirectory(dir=ROOT / ".artifacts") as scratch:
        bundle = Path(scratch) / RELEASE
        shutil.copytree(base, bundle, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        relative = "runtime/xml_group_variant_search.py"
        module = bundle / relative
        module.write_text(change_once(module.read_text(), OLD, NEW))
        shutil.copy2(TEST, bundle / "tests")
        readme = bundle / "README.md"
        readme.write_text(
            "# Experimental group evidence for a different leading leaf\n\n"
            "One corroborated group variant can guide retrieval when it identifies a new leading choice. "
            "An existing leader supported by the same group retains the original ordered list and scores.\n\n"
            + readme.read_text()
        )
        seal(bundle, {
            **manifest, "release_id": RELEASE, "status": "experimental", "base_release": BASE,
            "base_manifest_sha256": base_hash, "experiment": RUN,
            "evaluation": {"session": SESSION, "scope": "Protect the existing leading candidate under group agreement"},
            "artifact_origins": {
                **manifest.get("artifact_origins", {}),
                relative: "Verified group variant search with protection for the existing lead",
                f"tests/{TEST.name}": TEST.relative_to(TASK).as_posix(),
            },
        })
        return install(bundle, base.parent)


if __name__ == "__main__":
    print(build())
