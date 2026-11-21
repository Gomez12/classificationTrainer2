"""Package the reviewed semantic article-kind retry for offline inference."""

from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from build_machine_candidate import change_once
from framework.methodology.state import ROOT, digest, read_json
from framework.release_management.releases import install, seal, verify


TASK = ROOT / "tasks/product-classification"
STORE = ROOT / ".artifacts/releases/product-classification"
SESSION = "teacher-two-minute-20261121"
RELEASE = "v0.4.45-article-kind-retry-rc.1"
TEST = TASK / "experiments/candidates/article-kind/test_article_kind_retry.py"
NEW_CLASSIFY = '''    def classify(self, product, requested="nl-NL"):
        outcome, diagnostics = self._classify_once(product, requested)
        if self.article_kind_retry is not None:
            return self.article_kind_retry.retry(self, product, requested, outcome, diagnostics)
        return outcome, diagnostics

    def _classify_once(self, product, requested, *, ranked_override=None):
'''


def build():
    archive = read_json(TASK / f"experiments/evaluations/{SESSION}.json")
    reviews = {row["round"]: row for row in archive["rounds"] if row["round"] in {17, 18}}
    if set(reviews) != {17, 18} or any(
            row["status"] != "measured" or not row.get("teacher_review") for row in reviews.values()):
        raise ValueError("The matched French, Dutch and frozen synthetic results must be reviewed before packaging")
    original = reviews[18]["standalone_bundle"]
    base = ROOT / original["path"]
    manifest = verify(base)
    fingerprint = digest(base / "manifest.json")
    if fingerprint != original["manifest_sha256"]:
        raise ValueError("The approved reference package changed")
    with TemporaryDirectory(dir=ROOT / ".artifacts") as temporary:
        bundle = Path(temporary) / RELEASE
        shutil.copytree(base, bundle, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        origins = dict(manifest.get("artifact_origins", {}))
        for name, imports in {
            "article_kind_reserve": ("machine_function_search", "product_names", "role_retrieval"),
            "article_kind_retry": ("article_kind_reserve",),
        }.items():
            source = TASK / "tools" / f"{name}.py"
            text = source.read_text()
            for module in imports:
                text = change_once(text, f"from {module} import", f"from .{module} import")
            destination = bundle / "runtime" / source.name
            destination.write_text(text)
            compile(text, str(destination), "exec")
            origins[f"runtime/{source.name}"] = source.relative_to(TASK).as_posix()
        classifier = bundle / "runtime/classifier.py"
        text = change_once(classifier.read_text(), "from .article_context_options import",
                           "from .article_kind_retry import ArticleKindRetry\nfrom .article_context_options import")
        text = change_once(text, "        self.prefix_options = None\n",
                           "        self.prefix_options = None\n"
                           "        self.article_kind_retry = ArticleKindRetry() if self.article_series_review else None\n")
        text = change_once(text, '    def classify(self, product, requested="nl-NL"):\n', NEW_CLASSIFY)
        text = change_once(text, '        if self.search is not None or self.method == "lexical-v2":\n',
                           '        if ranked_override is not None:\n'
                           '            ranked = ranked_override\n'
                           '        elif self.search is not None or self.method == "lexical-v2":\n')
        compile(text, str(classifier), "exec")
        classifier.write_text(text)
        shutil.copyfile(TEST, bundle / "tests" / TEST.name)
        origins.update({"runtime/classifier.py": "Add a second semantic pass only for a corroborated role after abstention",
                        f"tests/{TEST.name}": TEST.relative_to(TASK).as_posix()})
        seal(bundle, {**manifest, "release_id": RELEASE, "status": "experimental",
                      "base_release": manifest["release_id"], "base_manifest_sha256": fingerprint,
                      "experiment": f"{SESSION}-19",
                      "evaluation": {"session": SESSION, "scope": "Abstention-only article-kind retry"},
                      "artifact_origins": origins})
        return install(bundle, STORE)


if __name__ == "__main__":
    print(build())
