"""Seal the scoped XML group-variant retrieval experiment."""

from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from build_machine_candidate import change_once
from build_standard_candidate import bundle_source
from build_xml_standard_review_candidate import RELEASE as BASE, build as build_standard_review
from framework.methodology.state import ROOT, digest, read_json
from framework.release_management.releases import install, seal, verify


TASK = Path(__file__).resolve().parents[1]
SESSION = "teacher-six-hour-20261120"
RUN = f"{SESSION}-48"
RELEASE = "v0.4.20-xml-group-variant-rc.1"
SOURCE = TASK / "tools/xml_group_variant_search.py"
TEST = TASK / "experiments/candidates/dutch-table/test_xml_group_variant_search.py"
IMPORTS = ("product_names", "xml_context_evidence", "xml_context_search")


def build():
    config = read_json(TASK / "experiments/configs" / f"{RUN}.json")
    archive = read_json(TASK / "experiments/evaluations" / f"{SESSION}.json")
    measured = next(row for row in archive["rounds"] if row["round"] == config["round"])
    if measured["status"] != "measured" or not measured.get("teacher_review"):
        raise ValueError("The group-variant strategy requires complete, reviewed retrieval measurements")
    if digest(SOURCE) != config["implementations"][SOURCE.relative_to(TASK).as_posix()]:
        raise ValueError("The group-variant ranking source differs from the measured protocol")

    base = ROOT / ".artifacts/releases/product-classification" / BASE
    if not base.is_dir():
        base = build_standard_review()
    manifest = verify(base)
    base_hash = digest(base / "manifest.json")
    if base_hash != config["reference"]["manifest_sha256"]:
        raise ValueError("The standard-review runtime differs from the measured package")
    with TemporaryDirectory(dir=ROOT / ".artifacts") as scratch:
        bundle = Path(scratch) / RELEASE
        shutil.copytree(base, bundle, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        runtime = bundle / "runtime"
        (runtime / SOURCE.name).write_text(bundle_source(SOURCE, IMPORTS))
        classifier = runtime / "classifier.py"
        text = change_once(classifier.read_text(), "from .xml_context_search import XMLContextSearch\n",
                           "from .xml_group_variant_search import XMLGroupVariantSearch\n")
        classifier.write_text(change_once(text,
            'self.series_search = XMLContextSearch(self.search, "xml_rank_article_fields")',
            "self.series_search = XMLGroupVariantSearch(self.catalog, self.search)"))
        shutil.copy2(TEST, bundle / "tests")
        readme = bundle / "README.md"
        readme.write_text(
            "# Experimental group variant retrieval\n\n"
            "A logistics-only article can use the complete group evidence for ranking when it identifies one "
            "explicit variant in the pinned catalog. The semantic model makes the final decision.\n\n"
            + readme.read_text()
        )
        seal(bundle, {
            **manifest, "release_id": RELEASE, "status": "experimental", "base_release": BASE,
            "base_manifest_sha256": base_hash, "experiment": RUN,
            "evaluation": {"session": SESSION, "scope": "Single group variant supported by numbered XML context"},
            "artifact_origins": {
                **manifest.get("artifact_origins", {}),
                f"runtime/{SOURCE.name}": SOURCE.relative_to(TASK).as_posix(),
                "runtime/classifier.py": "Verified XML standard review with an isolated group variant ranker",
                f"tests/{TEST.name}": TEST.relative_to(TASK).as_posix(),
            },
        })
        return install(bundle, base.parent)


if __name__ == "__main__":
    print(build())
