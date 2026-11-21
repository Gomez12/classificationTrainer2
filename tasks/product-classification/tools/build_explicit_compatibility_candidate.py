"""Seal the explicit compatibility review on the verified prefix release."""

from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from build_machine_candidate import change_once
from framework.methodology.state import ROOT, digest, read_json
from framework.release_management.releases import install, seal, verify

TASK = ROOT / "tasks/product-classification"
SESSION = "teacher-five-minute-20261121"
RELEASE = "v0.4.37-explicit-compatibility-rc.1"
SOURCE = TASK / "tools/explicit_compatibility_review.py"
TEST = TASK / "experiments/candidates/explicit-compatibility/test_explicit_compatibility_review.py"


def build():
    archive = read_json(TASK / f"experiments/evaluations/{SESSION}.json")
    reviewed = next(run for run in archive["rounds"] if run["round"] == 26)
    if reviewed["status"] != "measured" or not reviewed.get("teacher_review"):
        raise ValueError("Independent phrasing confirmation must be reviewed")
    reference = reviewed["standalone_bundle"]
    base = ROOT / reference["path"]
    manifest = verify(base)
    if digest(base / "manifest.json") != reference["manifest_sha256"]:
        raise ValueError("The verified base release changed")
    with TemporaryDirectory(dir=ROOT / ".artifacts") as temporary:
        bundle = Path(temporary) / RELEASE
        shutil.copytree(base, bundle, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        runtime = bundle / "runtime"
        source = change_once(SOURCE.read_text(), "from explicit_review import", "from .explicit_review import")
        source = change_once(source, "from product_names import", "from .product_names import")
        (runtime / SOURCE.name).write_text(source)
        classifier = runtime / "classifier.py"
        text = change_once(classifier.read_text(), "from .article_context_options import ArticleContextOptions",
                           "from .article_context_options import ArticleContextOptions\n"
                           "from .explicit_compatibility_review import ExplicitCompatibilityReview")
        text = change_once(text, '        self.method = method or self.config["method"]\n',
                           '        self.method = method or self.config["method"]\n'
                           '        self.explicit_compatibility = ExplicitCompatibilityReview() if self.method == "semantic-fusion" else None\n')
        trigger = '        if self.method == "semantic-fusion" and (reason := ArticleStandardReview().choose(product)):\n'
        classifier.write_text(change_once(text, trigger,
                                           '        if self.explicit_compatibility and (reason := self.explicit_compatibility.choose(product)):\n'
                                           '            diagnostics["explicit_compatibility_review"] = True\n'
                                           '            return outcome("needs_review", reason)\n'
                                           + trigger))
        shutil.copyfile(TEST, bundle / "tests" / TEST.name)
        seal(bundle, {**manifest, "release_id": RELEASE, "status": "experimental",
                      "base_release": manifest["release_id"], "base_manifest_sha256": reference["manifest_sha256"],
                      "experiment": f"{SESSION}-27",
                      "evaluation": {"session": SESSION, "scope": "Explicit compatibility-only delivery review"},
                      "artifact_origins": {**manifest.get("artifact_origins", {}),
                           f"runtime/{SOURCE.name}": SOURCE.relative_to(TASK).as_posix(),
                           "runtime/classifier.py": "Preserve the explicit unknown supplied article at the input review gate",
                           f"tests/{TEST.name}": TEST.relative_to(TASK).as_posix()}})
        return install(bundle, base.parent)


if __name__ == "__main__":
    print(build())
