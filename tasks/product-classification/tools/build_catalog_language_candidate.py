"""Seal the catalog language fallback as output-metadata handling."""

import argparse
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from build_machine_candidate import change_once
from framework.methodology.state import ROOT, digest, read_json
from framework.release_management.releases import install, seal, verify


TASK = ROOT / "tasks/product-classification"
SESSION = "teacher-ten-hour-20261120"
RELEASE = "v0.4.28-catalog-input-language-rc.1"


def build(session=SESSION, review_round=3, release=RELEASE, use_challenger=False):
    archive = read_json(TASK / f"experiments/evaluations/{session}.json")
    review = next(row for row in archive["rounds"] if row["round"] == review_round)
    if review["status"] != "measured" or not review.get("teacher_review"):
        raise ValueError("A completed Teacher review is required for this candidate")
    descriptor = review["challenger_bundle" if use_challenger else "standalone_bundle"]
    base = ROOT / descriptor["path"]
    manifest = verify(base)
    fingerprint = digest(base / "manifest.json")
    if fingerprint != descriptor["manifest_sha256"]:
        raise ValueError("The sealed comparison reference changed")
    source = TASK / "tools/catalog_language.py"
    config = read_json(TASK / f"experiments/configs/{SESSION}-03.json")
    if digest(source) != config["implementations"]["tools/catalog_language.py"]:
        raise ValueError("The measured language vocabulary implementation changed")
    with TemporaryDirectory(dir=ROOT / ".artifacts") as temporary:
        bundle = Path(temporary) / release
        shutil.copytree(base, bundle, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        detector = change_once(source.read_text(), "from product_names import", "from .product_names import")
        (bundle / "runtime/catalog_language.py").write_text(detector)
        classifier = bundle / "runtime/classifier.py"
        text = change_once(classifier.read_text(), "from .catalog import Catalog, terms",
                           "from .catalog import Catalog, terms\nfrom .catalog_language import CatalogLanguage")
        text = change_once(text, '        self.method = method or self.config["method"]',
                           '        self.method = method or self.config["method"]\n'
                           "        self.input_language = CatalogLanguage(self.catalog)")
        text = change_once(text, "    def finish(self, product, status, reason=None, detail=None, requested=\"nl-NL\"):\n",
                           "    def finish(self, product, status, reason=None, detail=None, requested=\"nl-NL\"):\n"
                           "        output_product = self.input_language.assign(product) if not product.reason else product\n")
        text = change_once(text, '"InputLanguage": product.language,', '"InputLanguage": output_product.language,')
        classifier.write_text(text)
        test = TASK / "experiments/candidates/catalog-language/test_catalog_language_metadata.py"
        shutil.copyfile(test, bundle / "tests" / test.name)
        seal(bundle, {**manifest, "release_id": release, "status": "experimental",
                      "base_release": manifest["release_id"], "base_manifest_sha256": fingerprint,
                      "experiment": f"{session}-{review_round + 1:02}",
                      "evaluation": {"session": session, "scope": "InputLanguage metadata with identical classification"},
                      "artifact_origins": {**manifest.get("artifact_origins", {}),
                                           "runtime/catalog_language.py": source.relative_to(TASK).as_posix(),
                                           "runtime/classifier.py": "Preserve the classification input and infer unknown output metadata",
                                           f"tests/{test.name}": test.relative_to(TASK).as_posix()}})
        return install(bundle, base.parent)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", default=SESSION)
    parser.add_argument("--review-round", type=int, default=3)
    parser.add_argument("--release", default=RELEASE)
    parser.add_argument("--use-challenger", action="store_true")
    args = parser.parse_args()
    print(build(args.session, args.review_round, args.release, args.use_challenger))
