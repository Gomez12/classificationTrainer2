"""Package the measured catalog and footwear policy over the sealed evidence release."""

from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from build_evidence_candidate import build as build_evidence
from framework.methodology.state import ROOT, digest
from framework.release_management.releases import install, seal, verify


TASK = Path(__file__).resolve().parents[1]
RELEASE = "v0.4.0-catalog-rc.1"
MODULES = {
    "catalog_textile.py": "textile_search",
    "footwear_aliases.py": "footwear_search",
}
IMPORT = "from .footwear_search import footwear_candidate\n"
FOOTWEAR = '("footwear", lambda: footwear_candidate(self.catalog, product, generic_only=True)),'
TEXTILE = '("textile", lambda: textile_candidate(self.catalog, product)),'


def build():
    existing = build_evidence()
    manifest = verify(existing)
    with TemporaryDirectory(dir=ROOT / ".artifacts") as directory:
        bundle = Path(directory) / RELEASE
        shutil.copytree(existing, bundle, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        runtime = bundle / "runtime"
        for name, dependency in MODULES.items():
            code = (TASK / "tools" / name).read_text()
            marker = f"from {dependency} import "
            if code.count(marker) != 1:
                raise ValueError(f"Unexpected runtime dependency in {name}")
            (runtime / name).write_text(code.replace(marker, f"from .{dependency} import "))
        classifier = runtime / "classifier.py"
        code = classifier.read_text()
        if any(code.count(marker) != 1 for marker in (IMPORT, FOOTWEAR, TEXTILE)):
            raise ValueError("The sealed evidence classifier changed its resolver insertion points")
        imports = ("from .catalog_textile import exact_garment_name\n"
                   "from .footwear_aliases import aliased_footwear_candidate\n")
        code = code.replace(IMPORT, IMPORT + imports)
        code = code.replace(FOOTWEAR, '("footwear", lambda: footwear_candidate(self.catalog, product, generic_only=True)\n'
                                      '                 or aliased_footwear_candidate(self.catalog, product)),')
        code = code.replace(TEXTILE, '("textile", lambda: exact_garment_name(\n'
                                    '    self.catalog, product, textile_candidate(self.catalog, product))),')
        classifier.write_text(code)
        readme = bundle / "README.md"
        readme.write_text(
            "# Catalog-name experimental candidate\n\n"
            "This bundle uses explicit garment names and compositions with the pinned EZ-base catalog. "
            "It recognizes additional footwear wording when an explicit grade is present. Other records "
            "use the pinned LFM3 ranker.\n\n" + readme.read_text()
        )
        descriptor = {
            **manifest, "release_id": RELEASE, "status": "experimental",
            "base_release": manifest["release_id"], "base_manifest_sha256": digest(existing / "manifest.json"),
            "experiment": "teacher-confirmation-20261119",
            "artifact_origins": {
                **manifest.get("artifact_origins", {}),
                **{f"runtime/{name}": f"tasks/product-classification/tools/{name}" for name in MODULES},
                "runtime/classifier.py": "explicit-evidence release with the measured catalog-name and footwear-alias policy",
            },
        }
        seal(bundle, descriptor)
        return install(bundle, existing.parent)


if __name__ == "__main__":
    print(build())
