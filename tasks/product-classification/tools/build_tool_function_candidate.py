"""Seal the reviewed physical tool evidence and the same semantic recovery."""

from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from build_machine_candidate import change_once
from framework.methodology.state import ROOT, digest, read_json
from framework.release_management.releases import install, seal, verify


TASK = ROOT / "tasks/product-classification"
STORE = ROOT / ".artifacts/releases/product-classification"
SESSION = "teacher-five-minute-20261121"
RELEASE = "v0.4.44-verified-tool-function-rc.1"
TEST = TASK / "experiments/candidates/tool-function/test_machine_function_scope.py"
MODULES = {
    "machine_function_search": ("legacy_article_search", "machine_evidence", "machine_article_fields"),
    "machine_article_fields": ("machine_evidence", "product_names"),
}
RECOVERY = """                    if isinstance(self.series_search, MachineFunctionSearch):
                        supported_tool = self.series_search.supported_leaf(product)
                        if supported_tool in diagnostics["candidates"]:
                            language = self.catalog.language(requested, supported_tool)
                            if language is not None:
                                diagnostics["tool_function_recovery"] = supported_tool
                                return outcome("classified", detail=self.catalog.result(supported_tool, language))
"""


def build():
    archive = read_json(TASK / f"experiments/evaluations/{SESSION}.json")
    review = next(row for row in archive["rounds"] if row["round"] == 67)
    if review["status"] != "measured" or not review.get("teacher_review"):
        raise ValueError("The controlled tool correction must be reviewed before packaging")
    descriptor = review["standalone_bundle"]
    base = ROOT / descriptor["path"]
    manifest = verify(base)
    fingerprint = digest(base / "manifest.json")
    if fingerprint != descriptor["manifest_sha256"]:
        raise ValueError("The reviewed classifier changed")
    with TemporaryDirectory(dir=ROOT / ".artifacts") as temporary:
        bundle = Path(temporary) / RELEASE
        shutil.copytree(base, bundle, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        origins = dict(manifest.get("artifact_origins", {}))
        for name, dependencies in MODULES.items():
            source = TASK / "tools" / f"{name}.py"
            text = source.read_text()
            for module in dependencies:
                text = change_once(text, f"from {module} import", f"from .{module} import")
            destination = bundle / "runtime" / source.name
            destination.write_text(text)
            compile(text, str(destination), "exec")
            origins[f"runtime/{source.name}"] = source.relative_to(TASK).as_posix()
        classifier = bundle / "runtime/classifier.py"
        text = change_once(classifier.read_text(), "from .legacy_article_search import LegacyArticleSearch",
                           "from .machine_function_search import MachineFunctionSearch")
        text = change_once(text, 'LegacyArticleSearch(self.search, "legacy_article_confirmed")',
                           "MachineFunctionSearch(self.catalog, self.search)")
        text = change_once(text, "                    if self.certified_hardware:\n",
                           RECOVERY + "                    if self.certified_hardware:\n")
        compile(text, str(classifier), "exec")
        classifier.write_text(text)
        shutil.copyfile(TEST, bundle / "tests" / TEST.name)
        origins.update({"runtime/classifier.py": "Offer and resolve one corroborated powered tool after semantic review",
                        f"tests/{TEST.name}": TEST.relative_to(TASK).as_posix()})
        seal(bundle, {**manifest, "release_id": RELEASE, "status": "experimental",
                      "base_release": manifest["release_id"], "base_manifest_sha256": fingerprint,
                      "experiment": f"{SESSION}-68",
                      "evaluation": {"session": SESSION, "scope": "Explicit whole-tool function and article power"},
                      "artifact_origins": origins})
        return install(bundle, STORE)


if __name__ == "__main__":
    print(build())
