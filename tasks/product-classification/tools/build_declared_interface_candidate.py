"""Seal the reviewed two-interface policy for an independent comparison."""

from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from build_machine_candidate import change_once
from cross_field_catalog import REFERENCE
from framework.methodology.state import ROOT, digest, read_json
from framework.release_management.releases import install, seal, verify


TASK = ROOT / "tasks/product-classification"
STORE = ROOT / ".artifacts/releases/product-classification"
SESSION = "teacher-two-minute-20261121"
RELEASE = "v0.4.46-declared-interface-rc.1"
TEST = TASK / "experiments/candidates/interface-variants/test_declared_interface.py"
MODULE_DEPENDENCIES = {
    "declared_interface_guard": ("catalog_qualifier_guard", "product_names"),
    "catalog_qualifier_guard": ("machine_evidence", "standard_evidence", "structured_standard",
                                "typed_machine_tap", "typed_standard_gate"),
}
MODEL_CHOICE = "                leaf = ranked[CHOICES.index(choice)][0]\n"
INTERFACE_CORRECTION = MODEL_CHOICE + """                if self.declared_interface and self.catalog.language(requested, leaf) is not None:
                    _, _, supported = self.declared_interface.compare(product.evidence, leaf, diagnostics["candidates"])
                    if supported is not None and self.catalog.language(requested, supported) is not None:
                        diagnostics["declared_interface_correction"] = supported
                        leaf = supported
"""


def build():
    archive = read_json(TASK / f"experiments/evaluations/{SESSION}.json")
    run = next(row for row in archive["rounds"] if row["round"] == 79)
    if (run["status"] != "measured" or not run.get("teacher_review")
            or run["interface_directed"] != {"cases": 20, "correct": 20, "required_changes": 6,
                                             "protected_boundaries": 14}):
        raise ValueError("The complete directed interface check must be reviewed before sealing")
    config = read_json(TASK / f"experiments/configs/{SESSION}-79.json")
    checked = [*(f"tools/{name}.py" for name in MODULE_DEPENDENCIES), "tools/cross_field_catalog.py"]
    if any(digest(TASK / relative) != config["implementations"][relative] for relative in checked):
        raise ValueError("The reviewed article interface sources changed")
    base = ROOT / run["standalone_bundle"]["path"]
    manifest = verify(base)
    checksum = digest(base / "manifest.json")
    if checksum != run["standalone_bundle"]["manifest_sha256"]:
        raise ValueError("The verified parent release changed")

    with TemporaryDirectory(dir=ROOT / ".artifacts") as staging:
        bundle = Path(staging) / RELEASE
        shutil.copytree(base, bundle, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        origins = dict(manifest.get("artifact_origins", {}))
        for name, imports in MODULE_DEPENDENCIES.items():
            source = TASK / "tools" / f"{name}.py"
            text = source.read_text()
            for module in imports:
                text = change_once(text, f"from {module} import", f"from .{module} import")
            if name == "declared_interface_guard":
                # Keep the verified constant without shipping an unused retrieval strategy.
                text = change_once(text, "from cross_field_catalog import REFERENCE\n", "")
                text = change_once(text, "WRENCH_SIZE =", f"REFERENCE = re.compile({REFERENCE.pattern!r}, re.I)\nWRENCH_SIZE =")
            destination = bundle / "runtime" / source.name
            compile(text, str(destination), "exec")
            destination.write_text(text)
            origins[f"runtime/{source.name}"] = source.relative_to(TASK).as_posix()

        classifier = bundle / "runtime/classifier.py"
        text = change_once(classifier.read_text(), "from .direct_title import DirectTitle\n",
                           "from .direct_title import DirectTitle\n"
                           "from .declared_interface_guard import DeclaredInterfaceGuard\n")
        text = change_once(text, "        self.search = None\n",
                           "        self.search = None\n"
                           '        self.declared_interface = DeclaredInterfaceGuard(self.catalog) '
                           'if self.method == "semantic-fusion" else None\n')
        text = change_once(text, MODEL_CHOICE, INTERFACE_CORRECTION)
        compile(text, str(classifier), "exec")
        classifier.write_text(text)
        shutil.copyfile(TEST, bundle / "tests" / TEST.name)
        origins.update({"runtime/classifier.py": "Check offered interface variants after the original semantic choice",
                        f"tests/{TEST.name}": TEST.relative_to(TASK).as_posix()})
        seal(bundle, {**manifest, "release_id": RELEASE, "status": "experimental",
                      "base_release": manifest["release_id"], "base_manifest_sha256": checksum,
                      "experiment": f"{SESSION}-80",
                      "evaluation": {"session": SESSION, "scope": "Explicit interfaces for reducing nipples and tube spanners"},
                      "artifact_origins": origins})
        return install(bundle, STORE)


if __name__ == "__main__":
    print(build())
