"""Seal the reviewed article evidence filter and explicit review policies."""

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
RELEASE = "v0.4.17-article-context-rc.1"
TEST = TASK / "experiments/candidates/dutch-table/test_article_context_options.py"
MODULES = {
    "article_context_options": (25, ("article_field_retrieval", "catalog_retrieval")),
    "unresolved_supply_review": (25, ("article_field_retrieval", "explicit_review", "product_names")),
    "unresolved_variant_review": (26, ("article_field_retrieval", "explicit_review", "product_names")),
}
SHARED = {
    "article_field_retrieval": ("product_names",),
    "explicit_review": ("product_names",),
    "catalog_retrieval": (),
    "product_names": (),
}


def build():
    evaluation = read_json(TASK / "experiments/evaluations" / f"{SESSION}.json")
    reviewed = {item["round"]: item for item in evaluation["rounds"]}
    configs = {number: read_json(TASK / "experiments/configs" / f"{SESSION}-{number:02}.json") for number in (25, 26)}
    for number in configs:
        if reviewed[number]["status"] != "measured" or not reviewed[number].get("teacher_review"):
            raise ValueError("The article evidence and review policies require completed Teacher reviews")
    base = ROOT / ".artifacts/releases/product-classification" / BASE
    if not base.is_dir():
        base = build_provenance()
    manifest = verify(base)
    base_hash = digest(base / "manifest.json")
    if any(config["reference"]["manifest_sha256"] != base_hash for config in configs.values()):
        raise ValueError("The article evidence baseline changed")
    with TemporaryDirectory(dir=ROOT / ".artifacts") as scratch:
        package = Path(scratch) / RELEASE
        shutil.copytree(base, package, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        runtime = package / "runtime"
        for name, (number, imports) in MODULES.items():
            source = TASK / "tools" / f"{name}.py"
            if digest(source) != configs[number]["implementations"][f"tools/{source.name}"]:
                raise ValueError(f"The sealed article policy differs from the reviewed source: {name}")
            (runtime / source.name).write_text(bundle_source(source, imports))
        for name, imports in SHARED.items():
            source = TASK / "tools" / f"{name}.py"
            if (runtime / source.name).read_text() != bundle_source(source, imports):
                raise ValueError(f"The sealed article policy dependency changed: {name}")

        classifier = runtime / "classifier.py"
        marker = "from .article_series_policy import ArticleSeriesReview, ArticleSeriesSearch\n"
        text = change_once(classifier.read_text(), marker, marker +
                           "from .article_context_options import ArticleContextOptions\n"
                           "from .unresolved_supply_review import UnresolvedSupplyReview\n"
                           "from .unresolved_variant_review import UnresolvedVariantReview\n")
        marker = '        self.article_series_review = ArticleSeriesReview() if self.method == "semantic-fusion" else None\n'
        text = change_once(text, marker, marker +
                           "        self.supply_review = UnresolvedSupplyReview() if self.article_series_review else None\n"
                           "        self.variant_review = UnresolvedVariantReview() if self.article_series_review else None\n")
        marker = "        if self.article_series_review and (reason := self.article_series_review.choose(product)):\n"
        text = change_once(text, marker,
                           "        if self.variant_review and (reason := self.variant_review.choose(product)):\n"
                           '            return outcome("needs_review", reason)\n'
                           "        if self.supply_review and (reason := self.supply_review.choose(product)):\n"
                           '            return outcome("needs_review", reason)\n' + marker)
        classifier.write_text(change_once(text, "                scores, seconds = self.model.choose(conversation, len(ranked))\n",
                              "                chooser = ArticleContextOptions(self.model) if self.supply_review else self.model\n"
                              "                scores, seconds = chooser.choose(conversation, len(ranked))\n"))
        shutil.copy2(TEST, package / "tests")
        readme = package / "README.md"
        readme.write_text(
            "# Experimental article-context candidate\n\n"
            "Scoped semantic choices use article fields without separately identified series information. "
            "The classifier retains explicit review when the source cannot establish the delivered item or its selected variant. "
            "Catalog candidates, runtime validation and the pinned language model remain identical to the table baseline.\n\n"
            + readme.read_text()
        )
        seal(package, {
            **manifest, "release_id": RELEASE, "status": "experimental", "base_release": BASE,
            "base_manifest_sha256": base_hash, "experiment": f"{SESSION}-26",
            "evaluation": {"session": SESSION, "scope": "Guarded semantic evidence and explicit unconfirmed delivery"},
            "artifact_origins": {
                **manifest.get("artifact_origins", {}),
                **{f"runtime/{name}.py": f"tools/{name}.py" for name in MODULES},
                "runtime/classifier.py": "Sealed table runtime with reviewed article and variant rules",
                f"tests/{TEST.name}": TEST.relative_to(TASK).as_posix(),
            },
        })
        return install(package, base.parent)


if __name__ == "__main__":
    print(build())
