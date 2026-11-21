"""Seal the standalone fixed-system-prompt reuse experiment."""

from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from build_machine_candidate import change_once
from framework.methodology.state import ROOT, digest, read_json
from framework.release_management.releases import install, seal, verify


TASK = ROOT / "tasks/product-classification"
SESSION = "teacher-five-minute-20261121"
RELEASE = "v0.4.34-prompt-prefix-cache-rc.1"
SOURCE = TASK / "tools/prefix_cache_options.py"
TEST = TASK / "experiments/candidates/prompt-prefix/test_prefix_cache.py"


def build():
    archive = read_json(TASK / f"experiments/evaluations/{SESSION}.json")
    run = next(row for row in archive["rounds"] if row["round"] == 10)
    if run["status"] != "measured" or not run.get("teacher_review"):
        raise ValueError("Verify the preceding measured Teacher checkpoint")
    reference = run["standalone_bundle"]
    base = ROOT / reference["path"]
    manifest = verify(base)
    fingerprint = digest(base / "manifest.json")
    if fingerprint != reference["manifest_sha256"]:
        raise ValueError("The pinned comparison bundle changed")
    with TemporaryDirectory(dir=ROOT / ".artifacts") as temporary:
        bundle = Path(temporary) / RELEASE
        shutil.copytree(base, bundle, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        shutil.copyfile(SOURCE, bundle / "runtime" / SOURCE.name)
        classifier = bundle / "runtime/classifier.py"
        text = change_once(classifier.read_text(), "from .article_context_options import ArticleContextOptions",
                           "from .article_context_options import ArticleContextOptions\n"
                           "from .prefix_cache_options import PrefixCacheOptions")
        text = change_once(text, "        self.model_failed = False\n",
                           "        self.model_failed = False\n        self.prefix_options = None\n")
        text = change_once(text,
                           "                active_model = self.model\n"
                           "                if self.article_series_review and self.series_search.query(product) is not None:\n"
                           '                    active_model = LegacyArticleOptions(self.model, "confirmed_article")\n',
                           "                active_model = self.model\n"
                           '                if self.method == "semantic-fusion" and self.adapter is None and getattr(self.model, "device", None) == "mps":\n'
                           "                    if self.prefix_options is None or self.prefix_options.model is not self.model:\n"
                           "                        self.prefix_options = PrefixCacheOptions(self.model)\n"
                           "                    active_model = self.prefix_options\n"
                           "                prefix_options = active_model if isinstance(active_model, PrefixCacheOptions) else None\n"
                           "                if self.article_series_review and self.series_search.query(product) is not None:\n"
                           '                    active_model = LegacyArticleOptions(active_model, "confirmed_article")\n')
        text = change_once(text, "                scores, seconds = chooser.choose(conversation, len(ranked))\n",
                           "                scores, seconds = chooser.choose(conversation, len(ranked))\n"
                           "                if prefix_options:\n"
                           '                    diagnostics["prefix_cache"] = prefix_options.last\n')
        classifier.write_text(text)
        shutil.copyfile(TEST, bundle / "tests" / TEST.name)
        seal(bundle, {**manifest, "release_id": RELEASE, "status": "experimental",
                      "base_release": manifest["release_id"], "base_manifest_sha256": fingerprint,
                      "experiment": f"{SESSION}-11",
                      "evaluation": {"session": SESSION, "scope": "Exact pinned system tokens on an unadapted Apple MPS model"},
                      "artifact_origins": {**manifest.get("artifact_origins", {}),
                                           f"runtime/{SOURCE.name}": SOURCE.relative_to(TASK).as_posix(),
                                           "runtime/classifier.py": "Use per-model system prefix on compatible MPS inference",
                                           f"tests/{TEST.name}": TEST.relative_to(TASK).as_posix()}})
        return install(bundle, base.parent)


if __name__ == "__main__":
    print(build())
