"""Package the measured footwear and maintenance policy as an isolated bundle."""

from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from build_catalog_candidate import build as build_catalog
from framework.methodology.state import ROOT, digest
from framework.release_management.releases import install, seal, verify


TASK = Path(__file__).resolve().parents[1]
RELEASE = "v0.4.1-context-rc.1"
SESSION = "teacher-confirmation-20261119"
MODULES = {
    "footwear_grade_spacing.py": ("footwear_search", "footwear_aliases"),
    "maintenance_title.py": ("maintenance_search",),
}
IMPORT = "from .catalog_textile import exact_garment_name\n"
RESOLVERS = '        if self.method == "semantic-fusion":\n            for name, resolver in (\n'
RESOLVED = "                if leaf:\n                    language = self.catalog.language(requested, leaf)\n"
RANKED = "            leaf = ranked[0][0]\n        language = self.catalog.language(requested, leaf)\n"
GUARD = 'if compatible_footwear and leaf.rsplit("/", 1)[0] in GEOMETRY:'


def build():
    base = build_catalog()
    manifest = verify(base)
    with TemporaryDirectory(dir=ROOT / ".artifacts") as directory:
        bundle = Path(directory) / RELEASE
        shutil.copytree(base, bundle, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        runtime = bundle / "runtime"
        for name, dependencies in MODULES.items():
            source = (TASK / "tools" / name).read_text()
            for dependency in dependencies:
                marker = f"from {dependency} import "
                if source.count(marker) != 1:
                    raise ValueError(f"Unexpected import for {dependency} in {name}")
                source = source.replace(marker, f"from .{dependency} import ")
            (runtime / name).write_text(source)

        classifier = runtime / "classifier.py"
        code = classifier.read_text()
        if any(code.count(marker) != 1 for marker in (IMPORT, RESOLVERS, RESOLVED, RANKED)):
            raise ValueError("The catalog bundle moved the classifier insertion points")
        imports = (
            "from .footwear_grade_spacing import footwear_host_in_title, unicode_footwear_candidate\n"
            "from .footwear_search import GEOMETRY\n"
            "from .maintenance_title import title_maintenance_candidate\n"
        )
        resolvers = (
            '        compatible_footwear = self.method == "semantic-fusion" and footwear_host_in_title(product)\n'
            + RESOLVERS
            + '                ("footwear", lambda: not compatible_footwear and\n'
              '                 unicode_footwear_candidate(self.catalog, product)),\n'
              '                ("maintenance", lambda: title_maintenance_candidate(\n'
              '                    self.catalog, product, specification_suffix=True)),\n'
        )
        code = code.replace(IMPORT, IMPORT + imports).replace(RESOLVERS, resolvers)
        code = code.replace(RESOLVED, (
            f"                if leaf:\n                    {GUARD}\n"
            '                        diagnostics["compatible_footwear"] = True\n'
            '                        return outcome("needs_review", "compatible_product_only")\n'
            "                    language = self.catalog.language(requested, leaf)\n"
        ))
        code = code.replace(RANKED, (
            f"            leaf = ranked[0][0]\n        {GUARD}\n"
            '            diagnostics["compatible_footwear"] = True\n'
            '            return outcome("needs_review", "compatible_product_only")\n'
            "        language = self.catalog.language(requested, leaf)\n"
        ))
        classifier.write_text(code)
        guide = bundle / "README.md"
        guide.write_text(
            "# Context-aware experimental candidate\n\n"
            "This bundle resolves explicit footwear grades that use Unicode spaces, "
            "distinguishes accessories from the shoe they fit and recognizes unambiguous "
            "maintenance names with a terminal standard code. Other products use the usual catalog "
            "evidence and LFM3 ranker. See the separate release decision for measured scope.\n\n"
            + guide.read_text()
        )
        descriptor = {
            **manifest, "release_id": RELEASE, "status": "experimental",
            "base_release": manifest["release_id"], "base_manifest_sha256": digest(base / "manifest.json"),
            "experiment": SESSION, "sealed_at": "2026-11-19T03:45:14+00:00",
            "evaluation": {
                "phase": "confirmed_components_packaging_pending",
                "frozen_confirmation_runs": [f"{SESSION}-{number:02}" for number in (10, 12, 14)],
                "packaging_replay_run": f"{SESSION}-15",
                "scope": "Targeted synthetic evidence. Refer to the session evaluation and release decision.",
            },
            "artifact_origins": {
                **manifest.get("artifact_origins", {}),
                **{f"runtime/{name}": f"tasks/product-classification/tools/{name}" for name in MODULES},
                "runtime/classifier.py": "catalog release with measured context-aware product resolution",
            },
        }
        seal(bundle, descriptor)
        return install(bundle, base.parent)


if __name__ == "__main__":
    print(build())
