"""Seal the previously measured hardware fallback with an actuation scope check."""

from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from build_machine_candidate import change_once
from framework.methodology.state import ROOT, digest, read_json
from framework.release_management.releases import install, seal, verify


TASK = ROOT / "tasks/product-classification"
STORE = ROOT / ".artifacts/releases/product-classification"
SESSION = "teacher-five-minute-20261121"
RELEASE = "v0.4.40-unambiguous-hardware-operator-rc.1"
PRIOR = "v0.4.33-local-hardware-claims-rc.1"
PRIOR_HASH = "5c372786f1770f0b550576224fc41bdeb38520ae9ba5c71fe9ca0978d55362af"
MODULE = "hardware_operator_choice"
TEST = f"test_{MODULE}.py"
REVIEW_BRANCH_START = '                if choice == ABSTAIN:'
REVIEW_BRANCH_END = '                leaf = ranked[CHOICES.index(choice)][0]'


def review_branch(text, start):
    beginning = text.index("\n" + start) + 1
    end = text.index("\n" + REVIEW_BRANCH_END, beginning) + 1
    return text[beginning:end]


def build():
    archive = read_json(TASK / f"experiments/evaluations/{SESSION}.json")
    review = next(row for row in archive["rounds"] if row["round"] == 47)
    if review["status"] != "measured" or not review.get("teacher_review"):
        raise ValueError("The Teacher must review the previous comparison")
    descriptor = review["standalone_bundle"]
    base = ROOT / descriptor["path"]
    manifest = verify(base)
    if digest(base / "manifest.json") != descriptor["manifest_sha256"]:
        raise ValueError("The reviewed base candidate changed")
    earlier = STORE / PRIOR
    earlier_manifest = verify(earlier)
    if (digest(earlier / "manifest.json") != PRIOR_HASH
            or earlier_manifest["catalog"] != manifest["catalog"]
            or earlier_manifest["models"] != manifest["models"]):
        raise ValueError("The previous hardware release or its dependencies changed")
    origins = dict(manifest.get("artifact_origins", {}))
    with TemporaryDirectory(dir=ROOT / ".artifacts") as temporary:
        bundle = Path(temporary) / RELEASE
        shutil.copytree(base, bundle, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        for name in ("certified_hardware", "hardware_claim_scope", "hardware_claim_context"):
            for relative in (f"runtime/{name}.py", f"tests/test_{name}.py"):
                shutil.copyfile(earlier / relative, bundle / relative)
                origins[relative] = f"{PRIOR}/{relative}"
        source = TASK / "tools" / f"{MODULE}.py"
        scope = bundle / "runtime/hardware_claim_scope.py"
        scope_source = change_once(scope.read_text(), "from .product_names",
                                   "from .hardware_operator_choice import competing_operators\nfrom .product_names")
        scope.write_text(change_once(scope_source, "    for text in variants:\n",
                                    "    for text in variants:\n"
                                    "        if competing_operators(text):\n"
                                    "            return False\n"))
        operator = change_once(source.read_text(), "from hardware_claim_context", "from .hardware_claim_context")
        relative = f"runtime/{MODULE}.py"
        (bundle / relative).write_text(operator)
        origins[relative] = source.relative_to(TASK).as_posix()
        test = TASK / "experiments/candidates/hardware-operator" / TEST
        shutil.copyfile(test, bundle / "tests" / TEST)
        origins[f"tests/{TEST}"] = test.relative_to(TASK).as_posix()
        classifier = bundle / "runtime/classifier.py"
        text = change_once(classifier.read_text(), "from .article_context_options import ArticleContextOptions",
                           "from .article_context_options import ArticleContextOptions\n"
                           "from .hardware_claim_scope import ScopedCertifiedHardware")
        method = '        self.method = method or self.config["method"]\n'
        text = change_once(text, method, method +
                           '        self.certified_hardware = (ScopedCertifiedHardware(self.catalog)\n'
                           '                                   if self.method == "semantic-fusion" else None)\n')
        before = review_branch(text, REVIEW_BRANCH_START)
        after = review_branch((earlier / "runtime/classifier.py").read_text(),
                              "                if choice == ABSTAIN or margin < self.config")
        classifier.write_text(change_once(text, before, after))
        for source_file in (classifier, scope, bundle / relative, bundle / "tests" / TEST):
            compile(source_file.read_bytes(), str(source_file), "exec")
        origins["runtime/classifier.py"] = f"Retain {PRIOR} hardware resolution only for unambiguous offered variants"
        origins["runtime/hardware_claim_scope.py"] = f"{PRIOR} extended by {source.relative_to(TASK).as_posix()}"
        seal(bundle, {**manifest, "release_id": RELEASE, "status": "experimental",
                      "base_release": manifest["release_id"], "base_manifest_sha256": descriptor["manifest_sha256"],
                      "experiment": f"{SESSION}-49",
                      "evaluation": {"session": SESSION, "scope": "Offered rated hardware with definite actuation"},
                      "artifact_origins": origins})
        return install(bundle, STORE)


if __name__ == "__main__":
    print(build())
