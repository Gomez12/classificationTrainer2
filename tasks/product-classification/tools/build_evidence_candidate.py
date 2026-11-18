"""Build the measured explicit-evidence policy as an independent runtime bundle."""

from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

from build_streaming_candidate import ROOT, TASK, build as build_streaming
from framework.methodology.state import digest
from framework.release_management.releases import install, seal, verify


RELEASE = "v0.3.0-evidence-rc.1"
RESOLVERS = ("footwear_search.py", "textile_search.py", "maintenance_search.py")
CLASSIFIER_IMPORT = "from .ingest import LANGUAGE_TAG\n"
CLASSIFIER_ENTRY = "        if not terms(product.evidence):\n"
EXPLICIT_POLICY = """        if self.method == "semantic-fusion":
            for name, resolver in (
                ("footwear", lambda: footwear_candidate(self.catalog, product, generic_only=True)),
                ("textile", lambda: textile_candidate(self.catalog, product)),
                ("maintenance", lambda: maintenance_candidate(self.catalog, product)),
            ):
                leaf = resolver()
                if leaf:
                    language = self.catalog.language(requested, leaf)
                    if language is None:
                        return outcome("needs_review", "description_language_unavailable")
                    diagnostics.update(candidates=[leaf], **{f"{name}_anchor": leaf})
                    return outcome("classified", detail=self.catalog.result(leaf, language))
"""


def build():
    streaming = build_streaming()
    manifest = verify(streaming)
    store = streaming.parent
    with TemporaryDirectory(dir=ROOT / ".artifacts") as directory:
        bundle = Path(directory) / RELEASE
        shutil.copytree(streaming, bundle, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        for name in RESOLVERS:
            shutil.copyfile(TASK / "tools" / name, bundle / "runtime" / name)
        classifier = bundle / "runtime/classifier.py"
        source = classifier.read_text()
        if source.count(CLASSIFIER_IMPORT) != 1 or source.count(CLASSIFIER_ENTRY) != 1:
            raise ValueError("The base runtime moved the explicit-evidence insertion points")
        imports = ("from .footwear_search import footwear_candidate\n"
                   "from .maintenance_search import maintenance_candidate\n"
                   "from .textile_search import textile_candidate\n")
        classifier.write_text(source.replace(CLASSIFIER_IMPORT, CLASSIFIER_IMPORT + imports)
                              .replace(CLASSIFIER_ENTRY, EXPLICIT_POLICY + CLASSIFIER_ENTRY))
        guide = bundle / "README.md"
        guide.write_text(
            "# Explicit-evidence experimental candidate\n\n"
            "This independent bundle resolves explicit footwear grades, textile compositions and maintenance "
            "product functions against its pinned EZ-base catalog. Other cases use the pinned LFM3 ranker. "
            "The supplier-streaming input contract is included. See the Teacher session report for measured evidence.\n\n"
            + guide.read_text()
        )
        descriptor = {
            **manifest, "release_id": RELEASE, "status": "experimental",
            "base_release": manifest["release_id"], "base_manifest_sha256": digest(streaming / "manifest.json"),
            "experiment": "teacher-synthetic-20261118-09",
            "artifact_origins": {
                **manifest.get("artifact_origins", {}),
                **{f"runtime/{name}": f"tasks/product-classification/tools/{name}" for name in RESOLVERS},
                "runtime/classifier.py": "streaming release classifier with explicitly resolved evidence paths",
            },
        }
        seal(bundle, descriptor)
        return install(bundle, store)


if __name__ == "__main__":
    if len(sys.argv) != 1:
        raise SystemExit("Usage: python tools/build_evidence_candidate.py")
    print(build())
