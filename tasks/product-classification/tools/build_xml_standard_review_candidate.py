"""Seal the verified XML article standard review in the independent runtime."""

from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from build_machine_candidate import change_once
from build_standard_candidate import bundle_source
from build_xml_rank_candidate import RELEASE as BASE, build as build_xml_rank
from framework.methodology.state import ROOT, digest, read_json
from framework.release_management.releases import install, seal, verify


TASK = Path(__file__).resolve().parents[1]
SESSION = "teacher-six-hour-20261120"
RUN = f"{SESSION}-37"
RELEASE = "v0.4.19-xml-standard-review-rc.1"
SOURCE = TASK / "tools/article_standard_review.py"
TEST = TASK / "experiments/candidates/standard-evidence/test_article_standard_review.py"


def build():
    config = read_json(TASK / "experiments/configs" / f"{RUN}.json")
    archive = read_json(TASK / "experiments/evaluations" / f"{SESSION}.json")
    measured = next(row for row in archive["rounds"] if row["round"] == config["round"])
    if measured["status"] != "measured" or not measured.get("teacher_review"):
        raise ValueError("The article standard guard requires a completed Teacher comparison")
    for path in (SOURCE, TEST):
        if digest(path) != config["implementations"][path.relative_to(TASK).as_posix()]:
            raise ValueError(f"The shipped standard review component changed: {path.name}")

    base = ROOT / ".artifacts/releases/product-classification" / BASE
    if not base.is_dir():
        base = build_xml_rank()
    manifest = verify(base)
    base_hash = digest(base / "manifest.json")
    if base_hash != config["reference"]["manifest_sha256"]:
        raise ValueError("The sealed XML ranking runtime differs from the replay")
    with TemporaryDirectory(dir=ROOT / ".artifacts") as scratch:
        bundle = Path(scratch) / RELEASE
        shutil.copytree(base, bundle, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        runtime = bundle / "runtime"
        dependencies = {"product_names": (), "technical_retrieval": ("product_names",)}
        for name, imports in dependencies.items():
            source = TASK / "tools" / f"{name}.py"
            if (digest(source) != config["implementations"][source.relative_to(TASK).as_posix()]
                    or (runtime / source.name).read_text() != bundle_source(source, imports)):
                raise ValueError(f"The verified standard review dependency changed: {name}")
        (runtime / SOURCE.name).write_text(bundle_source(SOURCE, dependencies))
        classifier = runtime / "classifier.py"
        original = "from .catalog import Catalog, terms\n"
        text = change_once(classifier.read_text(), original,
                           "from .article_standard_review import ArticleStandardReview\n" + original)
        marker = "        if self.variant_review and (reason := self.variant_review.choose(product)):\n"
        classifier.write_text(change_once(text, marker,
            '        if self.method == "semantic-fusion" and (reason := ArticleStandardReview().choose(product)):\n'
            '            return outcome("needs_review", reason)\n' + marker))
        shutil.copy2(TEST, bundle / "tests")
        readme = bundle / "README.md"
        readme.write_text(
            "# Experimental XML article standard review\n\n"
            "A single combined DIN ISO reference in the article description and a conflicting single value in "
            "the separate DIN/ISO field trigger review before catalog choice. Group descriptions and other input "
            "formats follow their original policies.\n\n" + readme.read_text()
        )
        seal(bundle, {
            **manifest, "release_id": RELEASE, "status": "experimental", "base_release": BASE,
            "base_manifest_sha256": base_hash, "experiment": RUN,
            "evaluation": {"session": SESSION, "scope": "Conflicting independently declared article standards"},
            "artifact_origins": {
                **manifest.get("artifact_origins", {}),
                f"runtime/{SOURCE.name}": SOURCE.relative_to(TASK).as_posix(),
                "runtime/classifier.py": "Verified XML ranking runtime with isolated article standard review",
                f"tests/{TEST.name}": TEST.relative_to(TASK).as_posix(),
            },
        })
        return install(bundle, base.parent)


if __name__ == "__main__":
    print(build())
