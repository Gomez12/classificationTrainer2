"""Seal a field-rank experiment using the original lexical score spacing."""

from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from build_field_rank_candidate import RELEASE as BASE, SESSION, TASK
from build_machine_candidate import change_once
from build_standard_candidate import bundle_source
from framework.methodology.state import ROOT, digest, read_json
from framework.release_management.releases import install, seal, verify


RUN = f"{SESSION}-05"
RELEASE = "v0.4.24-field-score-spacing-rc.1"
TEST = TASK / "experiments/candidates/label-coverage/test_field_score_spacing.py"


def build():
    evaluation = read_json(TASK / "experiments/evaluations" / f"{SESSION}.json")
    measured = next(row for row in evaluation["rounds"] if row["round"] == 5)
    if measured["status"] != "measured" or not measured.get("teacher_review"):
        raise ValueError("The issue-rate experiment requires a completed Teacher review")
    config = read_json(TASK / "experiments/configs" / f"{RUN}.json")
    base = ROOT / ".artifacts/releases/product-classification" / BASE
    manifest = verify(base)
    base_hash = digest(base / "manifest.json")
    if base_hash != config["challenger"]["manifest_sha256"]:
        raise ValueError("The previously measured field-fusion runtime changed")
    with TemporaryDirectory(dir=ROOT / ".artifacts") as scratch:
        bundle = Path(scratch) / RELEASE
        shutil.copytree(base, bundle, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        source = TASK / "tools/field_score_spacing.py"
        (bundle / "runtime/field_score_spacing.py").write_text(
            bundle_source(source, ("field_rank_fusion", "xml_context_search")))
        classifier = bundle / "runtime/classifier.py"
        text = change_once(classifier.read_text(), "from .field_rank_fusion import FieldRankFusion",
                           "from .field_score_spacing import FieldScoreSpacing")
        classifier.write_text(change_once(
            text, 'FieldRankFusion(self.search, "field_rank_fusion")', "FieldScoreSpacing(self.search)",
        ))
        shutil.copy2(TEST, bundle / "tests")
        seal(bundle, {
            **manifest, "release_id": RELEASE, "status": "experimental", "base_release": BASE,
            "base_manifest_sha256": base_hash, "experiment": RUN,
            "evaluation": {"session": SESSION, "scope": "Original lexical scores assigned by fused rank"},
            "artifact_origins": {
                **manifest.get("artifact_origins", {}),
                "runtime/field_score_spacing.py": source.relative_to(TASK).as_posix(),
                "runtime/classifier.py": "Sealed field fusion with original lexical score spacing",
                f"tests/{TEST.name}": TEST.relative_to(TASK).as_posix(),
            },
        })
        return install(bundle, base.parent)


if __name__ == "__main__":
    print(build())
