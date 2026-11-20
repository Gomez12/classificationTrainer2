"""Seal the measured field rank fusion with the original classifier policy."""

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
RUN = f"{SESSION}-04"
RELEASE = "v0.4.23-field-rank-fusion-rc.1"
TEST = TASK / "experiments/candidates/label-coverage/test_field_rank_fusion.py"
SOURCES = {
    "field_rank_fusion.py": ("field_reserve_retrieval", "xml_context_search"),
    "field_reserve_retrieval.py": ("article_series_policy", "catalog_retrieval", "product_names"),
}


def build():
    config = read_json(TASK / "experiments/configs" / f"{RUN}.json")
    measured = read_json(TASK / "experiments/evaluations" / f"{SESSION}.json")["rounds"][3]
    if measured["status"] != "measured" or not measured.get("teacher_review"):
        raise ValueError("The field rank fusion requires measured shortlist evidence")
    for name in SOURCES:
        path = f"tools/{name}"
        if digest(TASK / path) != config["implementations"][path]:
            raise ValueError(f"Measured search implementation differs: {path}")
    base = ROOT / ".artifacts/releases/product-classification" / BASE
    if not base.is_dir():
        base = build_standard_review()
    manifest = verify(base)
    if (base_hash := digest(base / "manifest.json")) != config["reference"]["manifest_sha256"]:
        raise ValueError("The measured reference runtime changed")
    with TemporaryDirectory(dir=ROOT / ".artifacts") as scratch:
        bundle = Path(scratch) / RELEASE
        shutil.copytree(base, bundle, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        runtime = bundle / "runtime"
        for name, dependencies in SOURCES.items():
            (runtime / name).write_text(bundle_source(TASK / "tools" / name, dependencies))
        classifier = runtime / "classifier.py"
        text = change_once(classifier.read_text(), "from .xml_context_search import XMLContextSearch\n",
                           "from .field_rank_fusion import FieldRankFusion\n")
        classifier.write_text(change_once(
            text, 'self.series_search = XMLContextSearch(self.search, "xml_rank_article_fields")',
            'self.series_search = FieldRankFusion(self.search, "field_rank_fusion")',
        ))
        shutil.copy2(TEST, bundle / "tests")
        seal(bundle, {
            **manifest, "release_id": RELEASE, "status": "experimental", "base_release": BASE,
            "base_manifest_sha256": base_hash, "experiment": RUN,
            "evaluation": {"session": SESSION, "scope": "Independent evidence field rank fusion"},
            "artifact_origins": {
                **manifest.get("artifact_origins", {}),
                **{f"runtime/{name}": f"tools/{name}" for name in SOURCES},
                "runtime/classifier.py": "Sealed standard review with independent field ranking",
                f"tests/{TEST.name}": TEST.relative_to(TASK).as_posix(),
            },
        })
        return install(bundle, base.parent)


if __name__ == "__main__":
    print(build())
