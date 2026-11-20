"""Seal the field-ranked reserves measured on the protected catalog shortlist."""

from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from build_machine_candidate import change_once
from build_standard_candidate import bundle_source
from build_table_provenance_candidate import RELEASE as BASE, build as build_provenance
from framework.methodology.state import ROOT, digest, read_json
from framework.release_management.releases import install, seal, verify


TASK = Path(__file__).resolve().parents[1]
SESSION = "teacher-six-hour-20261120"
RUN = f"{SESSION}-20"
RELEASE = "v0.4.16-field-reserve-rc.1"
TEST = TASK / "experiments/candidates/dutch-table/test_field_reserve.py"
DEPENDENCIES = {
    "field_reserve_retrieval": ("article_series_policy", "catalog_retrieval", "product_names"),
    "article_series_policy": ("article_field_retrieval", "explicit_review"),
    "article_field_retrieval": ("product_names",),
    "catalog_retrieval": (),
    "product_names": (),
}


def build():
    config = read_json(TASK / "experiments/configs" / f"{RUN}.json")
    evaluation = read_json(TASK / "experiments/evaluations" / f"{SESSION}.json")
    reviewed = next(item for item in evaluation["rounds"] if item["round"] == config["round"])
    if reviewed["status"] != "measured" or not reviewed.get("teacher_review"):
        raise ValueError("The source field reserve needs a complete Teacher review")
    base = ROOT / ".artifacts/releases/product-classification" / BASE
    if not base.is_dir():
        base = build_provenance()
    manifest = verify(base)
    base_hash = digest(base / "manifest.json")
    if base_hash != config["reference"]["manifest_sha256"]:
        raise ValueError("The source field experiment package changed")
    with TemporaryDirectory(dir=ROOT / ".artifacts") as scratch:
        package = Path(scratch) / RELEASE
        shutil.copytree(base, package, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        runtime = package / "runtime"
        for name, imports in DEPENDENCIES.items():
            filename = f"{name}.py"
            source = TASK / "tools" / filename
            if digest(source) != config["implementations"][f"tools/{filename}"]:
                raise ValueError(f"Source differs from the measured field reserve: {name}")
            code = bundle_source(source, imports)
            if name == "field_reserve_retrieval":
                (runtime / filename).write_text(code)
            elif (runtime / filename).read_text() != code:
                raise ValueError(f"Deployed field reserve dependency changed: {name}")
        classifier = runtime / "classifier.py"
        text = change_once(classifier.read_text(),
                           "from .article_series_policy import ArticleSeriesReview, ArticleSeriesSearch\n",
                           "from .article_series_policy import ArticleSeriesReview\n"
                           "from .field_reserve_retrieval import FieldReserveSearch\n")
        classifier.write_text(change_once(text, "self.series_search = ArticleSeriesSearch(self.search)",
                              'self.series_search = FieldReserveSearch(self.search, "field_rank_reserve")'))
        shutil.copy2(TEST, package / "tests")
        readme = package / "README.md"
        readme.write_text(
            "# Experimental field-ranked catalog shortlist\n\n"
            "The normal semantic classifier keeps its leading candidates. Independent evidence "
            "from article titles, descriptions and selected product properties ranks the remaining slots. "
            "The original semantic model, review thresholds and output validation remain in use.\n\n"
            + readme.read_text()
        )
        seal(package, {
            **manifest, "release_id": RELEASE, "status": "experimental", "base_release": BASE,
            "base_manifest_sha256": base_hash, "experiment": RUN,
            "evaluation": {"session": SESSION, "scope": "Protected title, description and property candidate retrieval"},
            "artifact_origins": {
                **manifest.get("artifact_origins", {}),
                "runtime/field_reserve_retrieval.py": "tools/field_reserve_retrieval.py",
                "runtime/classifier.py": "Sealed table provenance classifier with field reserve search",
                f"tests/{TEST.name}": TEST.relative_to(TASK).as_posix(),
            },
        })
        return install(package, base.parent)


if __name__ == "__main__":
    print(build())
