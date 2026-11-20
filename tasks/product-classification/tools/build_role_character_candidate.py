"""Seal the measured role-character shortlist with the existing LFM3 policy."""

from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from build_machine_candidate import change_once
from build_reproducible_retrieval_candidate import RELEASE as BASE, SESSION, build as build_base
from build_standard_candidate import bundle_source
from framework.methodology.state import ROOT, digest, read_json
from framework.release_management.releases import install, seal, verify


TASK = Path(__file__).resolve().parents[1]
RUN = f"{SESSION}-23"
RELEASE = "v0.4.27-role-character-rc.1"
SOURCES = {
    "role_retrieval.py": ("catalog_retrieval", "product_names"),
    "product_role_search.py": ("role_retrieval",),
}


def build():
    config = read_json(TASK / "experiments/configs" / f"{RUN}.json")
    archive = read_json(TASK / "experiments/evaluations" / f"{SESSION}.json")
    run = next(item for item in archive["rounds"] if item["round"] == 23)
    if run["status"] != "measured" or not run.get("teacher_review"):
        raise ValueError("The reference role-character comparison requires Teacher review")
    if digest(TASK / "tools/role_retrieval.py") != config["implementations"]["tools/role_retrieval.py"]:
        raise ValueError("The measured role-character implementation changed")
    base = ROOT / ".artifacts/releases/product-classification" / BASE
    if not base.is_dir():
        base = build_base()
    manifest = verify(base)
    fingerprint = digest(base / "manifest.json")
    if fingerprint != config["reference"]["manifest_sha256"]:
        raise ValueError("The measured deterministic base changed")
    with TemporaryDirectory(dir=ROOT / ".artifacts") as temporary:
        bundle = Path(temporary) / RELEASE
        shutil.copytree(base, bundle, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        runtime = bundle / "runtime"
        for name, dependencies in SOURCES.items():
            (runtime / name).write_text(bundle_source(TASK / "tools" / name, dependencies))
        classifier = runtime / "classifier.py"
        text = change_once(classifier.read_text(), "from .xml_context_search import XMLContextSearch\n",
                           "from .product_role_search import ProductRoleSearch\n")
        classifier.write_text(change_once(
            text, 'self.series_search = XMLContextSearch(self.search, "xml_rank_article_fields")',
            "self.series_search = ProductRoleSearch(self.catalog, self.search)",
        ))
        seal(bundle, {**manifest, "release_id": RELEASE, "status": "experimental", "base_release": BASE,
                      "base_manifest_sha256": fingerprint, "experiment": RUN,
                      "evaluation": {"session": SESSION, "scope": "Measured role-character shortlist"},
                      "artifact_origins": {**manifest.get("artifact_origins", {}),
                                           **{f"runtime/{name}": f"tools/{name}" for name in SOURCES},
                                           "runtime/classifier.py": "Deterministic base with role-character retrieval"}})
        return install(bundle, base.parent)


if __name__ == "__main__":
    print(build())
