"""Package the four confirmed supplier evidence resolvers over the context release."""

from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from build_context_candidate import SESSION, build as build_context
from framework.methodology.state import ROOT, digest, read_json
from framework.release_management.releases import install, seal, verify


TASK = Path(__file__).resolve().parents[1]
RELEASE = "v0.4.2-supplier-rc.1"
MODULES = {
    "maintenance_compounds": ("maintenance_search", "maintenance_title"),
    "garment_primary": ("catalog_textile",),
    "denim_identity": ("catalog_textile", "maintenance_title", "textile_search"),
    "workwear_names": ("catalog_textile", "maintenance_title"),
}
RESOLVERS = (
    ("maintenance", "maintenance_compounds", "compound_maintenance_candidate"),
    ("textile", "garment_primary", "primary_garment_candidate"),
    ("textile", "denim_identity", "denim_trouser_candidate"),
    ("textile", "workwear_names", "workwear_name_candidate"),
)
IMPORT = "from .maintenance_title import title_maintenance_candidate\n"
INSERTION = ('                ("maintenance", lambda: title_maintenance_candidate(\n'
             '                    self.catalog, product, specification_suffix=True)),\n')


def build():
    previous = build_context()
    manifest = verify(previous)
    measured = read_json(TASK / "experiments/runs" / f"{SESSION}-26.json")
    if measured["status"] != "completed":
        raise ValueError("The confirmed component experiment is unavailable")
    with TemporaryDirectory(dir=ROOT / ".artifacts") as directory:
        bundle = Path(directory) / RELEASE
        shutil.copytree(previous, bundle, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        runtime = bundle / "runtime"
        for module, dependencies in MODULES.items():
            file = f"{module}.py"
            source = (TASK / "tools" / file).read_text()
            for dependency in dependencies:
                marker = f"from {dependency} import "
                if source.count(marker) != 1:
                    raise ValueError(f"Unexpected {dependency} import in {file}")
                source = source.replace(marker, f"from .{dependency} import ")
            (runtime / file).write_text(source)

        classifier = runtime / "classifier.py"
        code = classifier.read_text()
        if code.count(IMPORT) != 1 or code.count(INSERTION) != 1:
            raise ValueError("The context classifier moved its resolver insertion points")
        imports = "".join(f"from .{module} import {resolver}\n" for _, module, resolver in RESOLVERS)
        resolvers = "".join(
            f'                ("{kind}", lambda: {resolver}(self.catalog, product)),\n'
            for kind, _, resolver in RESOLVERS
        )
        classifier.write_text(code.replace(IMPORT, IMPORT + imports).replace(INSERTION, INSERTION + resolvers))
        readme = bundle / "README.md"
        readme.write_text(
            "# Supplier evidence experimental candidate\n\n"
            "This bundle expands explicit product handling for mixed denim, workwear names and compositions, "
            "uniquely named apparel, and maintenance compounds with corroborating delivery forms. "
            "The pinned LFM3 model still ranks cases that lack exact evidence. "
            "See the separate release decision for measured scope and remaining limitations.\n\n"
            + readme.read_text()
        )
        descriptor = {
            **manifest, "release_id": RELEASE, "status": "experimental",
            "base_release": manifest["release_id"], "base_manifest_sha256": digest(previous / "manifest.json"),
            "experiment": SESSION,
            "sealed_at": "2026-11-19T05:02:26+00:00",
            "evaluation": {
                "phase": "confirmed_components_packaging_pending",
                "frozen_confirmation_runs": [f"{SESSION}-26"],
                "confirmed_components_measured_at": measured["finished_at"],
                "scope": "Targeted synthetic confirmation of supplier evidence. The release decision tracks independent replay.",
            },
            "artifact_origins": {
                **manifest.get("artifact_origins", {}),
                **{f"runtime/{module}.py": f"tasks/product-classification/tools/{module}.py" for module in MODULES},
                "runtime/classifier.py": "context release with measured supplier evidence resolvers",
            },
        }
        seal(bundle, descriptor)
        return install(bundle, previous.parent)


if __name__ == "__main__":
    print(build())
