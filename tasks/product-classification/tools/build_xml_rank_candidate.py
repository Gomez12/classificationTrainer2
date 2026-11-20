"""Seal the measured XML-specific article shortlist without changing semantic choices."""

from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from build_article_context_candidate import RELEASE as BASE, build as build_context
from build_machine_candidate import change_once
from build_standard_candidate import bundle_source
from framework.methodology.state import ROOT, digest, read_json
from framework.release_management.releases import install, seal, verify


TASK = Path(__file__).resolve().parents[1]
SESSION = "teacher-six-hour-20261120"
RUN = f"{SESSION}-33"
RELEASE = "v0.4.18-xml-ranking-rc.1"
TEST = TASK / "experiments/candidates/dutch-table/test_xml_context_search.py"
MODULES = {
    "xml_context_evidence": ("product_names",),
    "xml_context_search": ("article_field_retrieval", "article_series_policy", "product_names", "xml_context_evidence"),
}
SHARED = {
    "product_names": (),
    "article_field_retrieval": ("product_names",),
    "article_series_policy": ("article_field_retrieval", "explicit_review"),
}
PREVIOUS_RANKING = """            search = self.search
            if self.article_series_review:
                if self.series_search is None or self.series_search.lexical is not self.search:
                    self.series_search = ArticleSeriesSearch(self.search)
                search = self.series_search
            ranked = search.retrieve(product.evidence, self.config.get("hybrid_limit", 8), product.language)
"""
XML_RANKING = """            limit = self.config.get("hybrid_limit", 8)
            if self.article_series_review:
                if self.series_search is None or self.series_search.baseline.lexical is not self.search:
                    self.series_search = XMLContextSearch(self.search, "xml_rank_article_fields")
                ranked = self.series_search.retrieve_product(product, limit)
            else:
                ranked = self.search.retrieve(product.evidence, limit, product.language)
"""


def build():
    config = read_json(TASK / "experiments/configs" / f"{RUN}.json")
    archive = read_json(TASK / "experiments/evaluations" / f"{SESSION}.json")
    reviewed = next(row for row in archive["rounds"] if row["round"] == config["round"])
    if reviewed["status"] != "measured" or not reviewed.get("teacher_review"):
        raise ValueError("The XML ranking requires complete reviewed retrieval measurements")
    base = ROOT / ".artifacts/releases/product-classification" / BASE
    if not base.is_dir():
        base = build_context()
    manifest = verify(base)
    base_hash = digest(base / "manifest.json")
    if base_hash != config["reference"]["manifest_sha256"]:
        raise ValueError("The verified article-context runtime changed")
    with TemporaryDirectory(dir=ROOT / ".artifacts") as scratch:
        package = Path(scratch) / RELEASE
        shutil.copytree(base, package, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        runtime = package / "runtime"
        for name, imports in {**MODULES, **SHARED}.items():
            source = TASK / "tools" / f"{name}.py"
            if digest(source) != config["implementations"][f"tools/{source.name}"]:
                raise ValueError(f"The sealed XML ranking source differs from the measured protocol: {name}")
            converted = bundle_source(source, imports)
            if name in MODULES:
                (runtime / source.name).write_text(converted)
            elif (runtime / source.name).read_text() != converted:
                raise ValueError(f"The installed XML ranking dependency changed: {name}")
        classifier = runtime / "classifier.py"
        text = change_once(classifier.read_text(),
                           "from .article_series_policy import ArticleSeriesReview, ArticleSeriesSearch\n",
                           "from .article_series_policy import ArticleSeriesReview\n"
                           "from .xml_context_search import XMLContextSearch\n")
        classifier.write_text(change_once(text, PREVIOUS_RANKING, XML_RANKING))
        shutil.copy2(TEST, package / "tests")
        readme = package / "README.md"
        readme.write_text(
            "# Experimental article-focused XML ranking\n\n"
            "WebshopXML products with a distinct article description rank catalog candidates from the article fields. "
            "Numbered group specifications remain available to the original model choice and review policy. "
            "Other input records use the existing article-series retrieval.\n\n" + readme.read_text()
        )
        seal(package, {
            **manifest, "release_id": RELEASE, "status": "experimental", "base_release": BASE,
            "base_manifest_sha256": base_hash, "experiment": RUN,
            "evaluation": {"session": SESSION, "scope": "Article-specific ranking for numbered XML evidence"},
            "artifact_origins": {
                **manifest.get("artifact_origins", {}),
                **{f"runtime/{name}.py": f"tools/{name}.py" for name in MODULES},
                "runtime/classifier.py": "Verified article-context runtime with isolated XML retrieval",
                f"tests/{TEST.name}": TEST.relative_to(TASK).as_posix(),
            },
        })
        return install(package, base.parent)


if __name__ == "__main__":
    print(build())
