"""Seal the measured catalog label coverage ranking as an experimental package."""

from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from build_machine_candidate import change_once
from build_standard_candidate import bundle_source
from build_xml_standard_review_candidate import RELEASE as BASE, build as build_standard_review
from framework.methodology.state import ROOT, digest, read_json
from framework.release_management.releases import install, seal, verify


TASK = Path(__file__).resolve().parents[1]
SESSION = "teacher-four-hour-20261120"
RUN = f"{SESSION}-01"
RELEASE = "v0.4.22-label-coverage-rc.1"
SOURCE = TASK / "tools/label_coverage_search.py"
TEST = TASK / "experiments/candidates/label-coverage/test_label_coverage.py"


def build():
    config = read_json(TASK / "experiments/configs" / f"{RUN}.json")
    result = read_json(TASK / "experiments/evaluations" / f"{SESSION}.json")["rounds"][0]
    if result["status"] != "measured" or not result.get("teacher_review"):
        raise ValueError("The coverage ranker requires completed retrieval measurements and Teacher review")
    if digest(SOURCE) != config["implementations"][SOURCE.relative_to(TASK).as_posix()]:
        raise ValueError("The selected retrieval source changed")
    base = ROOT / ".artifacts/releases/product-classification" / BASE
    if not base.is_dir():
        base = build_standard_review()
    manifest = verify(base)
    base_hash = digest(base / "manifest.json")
    if base_hash != config["reference"]["manifest_sha256"]:
        raise ValueError("The measured reference package changed")

    with TemporaryDirectory(dir=ROOT / ".artifacts") as workspace:
        bundle = Path(workspace) / RELEASE
        shutil.copytree(base, bundle, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        runtime = bundle / "runtime"
        role = TASK / "tools/role_retrieval.py"
        expected_role = bundle_source(role, ("catalog_retrieval", "product_names"))
        if (runtime / role.name).read_text() != expected_role:
            raise ValueError("The article evidence fields in the sealed package differ from the measured ranker")
        (runtime / SOURCE.name).write_text(bundle_source(SOURCE, ("role_retrieval", "xml_context_search")))
        classifier = runtime / "classifier.py"
        text = change_once(classifier.read_text(), "from .xml_context_search import XMLContextSearch\n",
                           "from .label_coverage_search import LabelCoverageSearch\n")
        classifier.write_text(change_once(
            text, 'self.series_search = XMLContextSearch(self.search, "xml_rank_article_fields")',
            'self.series_search = LabelCoverageSearch(self.catalog, self.search, "label_coverage_blend")',
        ))
        shutil.copy2(TEST, bundle / "tests")
        seal(bundle, {
            **manifest, "release_id": RELEASE, "status": "experimental", "base_release": BASE,
            "base_manifest_sha256": base_hash, "experiment": RUN,
            "evaluation": {"session": SESSION, "scope": "Localized leaf evidence with the same semantic policy"},
            "artifact_origins": {
                **manifest.get("artifact_origins", {}),
                f"runtime/{SOURCE.name}": SOURCE.relative_to(TASK).as_posix(),
                "runtime/classifier.py": "Catalog label coverage over verified XML standard review",
                f"tests/{TEST.name}": TEST.relative_to(TASK).as_posix(),
            },
        })
        return install(bundle, base.parent)


if __name__ == "__main__":
    print(build())
