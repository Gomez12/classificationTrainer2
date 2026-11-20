"""Seal the scoped article-series retrieval and review policy."""

from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from build_archive_tabular_candidate import RELEASE as BASE, build as build_archive
from build_machine_candidate import change_once
from build_standard_candidate import bundle_source
from framework.methodology.state import ROOT, digest, read_json
from framework.release_management.releases import install, seal, verify


TASK = Path(__file__).resolve().parents[1]
SESSION = "teacher-six-hour-20261120"
RUN = f"{SESSION}-11"
RELEASE = "v0.4.14-article-series-rc.1"
TEST = TASK / "experiments/candidates/dutch-table/test_article_series_policy.py"
MODULES = {
    "article_field_retrieval": ("product_names",),
    "article_series_policy": ("article_field_retrieval", "explicit_review"),
}
SEARCH = '''            ranked = self.search.retrieve(product.evidence, self.config.get("hybrid_limit", 8), product.language)
'''
SCOPED_SEARCH = '''            search = self.search
            if self.article_series_review:
                if self.series_search is None or self.series_search.lexical is not self.search:
                    self.series_search = ArticleSeriesSearch(self.search)
                search = self.series_search
            ranked = search.retrieve(product.evidence, self.config.get("hybrid_limit", 8), product.language)
'''


def build():
    config = read_json(TASK / "experiments/configs" / f"{RUN}.json")
    evaluation = read_json(TASK / "experiments/evaluations" / f"{SESSION}.json")
    reviewed = next(item for item in evaluation["rounds"] if item["round"] == config["round"])
    if reviewed["status"] != "measured" or not reviewed.get("teacher_review"):
        raise ValueError("The scoped article series policy needs a complete Teacher review")
    base = ROOT / ".artifacts/releases/product-classification" / BASE
    if not base.is_dir():
        base = build_archive()
    manifest = verify(base)
    base_hash = digest(base / "manifest.json")
    if base_hash != reviewed["standalone_bundle"]["manifest_sha256"]:
        raise ValueError("The tested archive runtime differs from the source package")
    for name in (*MODULES, "explicit_review", "product_names"):
        path = f"tools/{name}.py"
        if digest(TASK / path) != config["implementations"][path]:
            raise ValueError(f"Series policy source differs from the measured configuration: {name}")
    with TemporaryDirectory(dir=ROOT / ".artifacts") as scratch:
        bundle = Path(scratch) / RELEASE
        shutil.copytree(base, bundle, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        runtime = bundle / "runtime"
        for module, dependencies in MODULES.items():
            source = TASK / "tools" / f"{module}.py"
            (runtime / source.name).write_text(bundle_source(source, dependencies))
        for module, dependencies in {"product_names": (), "explicit_review": ("product_names",)}.items():
            source = TASK / "tools" / f"{module}.py"
            if (runtime / source.name).read_text() != bundle_source(source, dependencies):
                raise ValueError(f"The installed series policy dependency changed: {module}")
        classifier = runtime / "classifier.py"
        marker = "from .retrieval import ProductSearch, evidence_terms\n"
        text = change_once(classifier.read_text(), marker,
                           marker + "from .article_series_policy import ArticleSeriesReview, ArticleSeriesSearch\n")
        marker = "        self.search = None\n"
        text = change_once(text, marker, marker +
                           '        self.article_series_review = ArticleSeriesReview() if self.method == "semantic-fusion" else None\n'
                           '        self.series_search = None\n')
        marker = '        compatible_footwear = self.method == "semantic-fusion" and footwear_host_in_title(product)\n'
        text = change_once(text, marker,
                           '        if self.article_series_review and (reason := self.article_series_review.choose(product)):\n'
                           '            return outcome("needs_review", reason)\n' + marker)
        classifier.write_text(change_once(text, SEARCH, SCOPED_SEARCH))
        shutil.copy2(TEST, bundle / "tests")
        readme = bundle / "README.md"
        readme.write_text("# Experimental article-series candidate\n\n"
                          "Recognized articles with separate supplier series context use article-specific search weights "
                          "and the explicit uncertainty check. Other records use the original classifier policy. "
                          "The package uses the same pinned local semantic model.\n\n" + readme.read_text())
        descriptor = {
            **manifest, "release_id": RELEASE, "status": "experimental",
            "base_release": BASE, "base_manifest_sha256": base_hash, "experiment": RUN,
            "evaluation": {"session": SESSION, "scope": "Scoped series policy and blinded Dutch table confirmation"},
            "artifact_origins": {**manifest.get("artifact_origins", {}),
                **{f"runtime/{module}.py": f"tools/{module}.py" for module in MODULES},
                "runtime/classifier.py": "Sealed archive runtime with inspected scoped retrieval and review",
                f"tests/{TEST.name}": TEST.relative_to(TASK).as_posix()},
        }
        seal(bundle, descriptor)
        return install(bundle, base.parent)


if __name__ == "__main__":
    print(build())
