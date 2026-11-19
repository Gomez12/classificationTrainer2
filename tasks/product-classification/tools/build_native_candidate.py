"""Build the sealed legacy supplier XML candidate."""

from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from build_archive_candidate import build as build_archive
from framework.methodology.state import ROOT, digest
from framework.release_management.releases import install, seal, verify


TASK = Path(__file__).resolve().parents[1]
RELEASE = "v0.4.4-native-rc.1"
SESSION = "teacher-multisource-20261119"
PROTOTYPE = TASK / "experiments/candidates/native-streaming"
IMPORT = "from .ingest import Product, safe_parse\n"
MARKER = '        with path.open("rb") as stream:\n'
LEGACY_ROUTE = '''        if suffix == ".xml" and is_legacy_webshop(path):
            records = legacy_records(path)
            first = next(records, None)
            if first is None:
                yield Product(path.name, "$", None, None, "", "und", "no_product_records")
            else:
                yield first.product
                for record in records:
                    yield record.product
            return
'''


def build():
    base = build_archive(recover_invalid_archive=True)
    manifest = verify(base)
    with TemporaryDirectory(dir=ROOT / ".artifacts") as scratch:
        bundle = Path(scratch) / RELEASE
        shutil.copytree(base, bundle, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        runtime = bundle / "runtime"
        shutil.copy2(PROTOTYPE / "legacy_supplier.py", runtime)
        shutil.copy2(PROTOTYPE / "test_legacy_supplier.py", bundle / "tests")
        router = runtime / "supplier_input.py"
        source = router.read_text()
        if source.count(IMPORT) != 1 or source.count(MARKER) != 1:
            raise ValueError("Unexpected supplier router")
        router.write_text(source.replace(IMPORT, IMPORT + "from .legacy_supplier import is_legacy_webshop, legacy_records\n")
                          .replace(MARKER, LEGACY_ROUTE + MARKER))
        readme = bundle / "README.md"
        readme.write_text(
            "# Experimental native supplier XML candidate\n\n"
            "The file parser supports the legacy WebShopXML schema with ProductGroup and ProductDetail elements. "
            "Each product detail retains its article identity and inherits recognized group evidence.\n\n" + readme.read_text()
        )
        descriptor = {
            **manifest, "release_id": RELEASE, "status": "experimental",
            "base_release": manifest["release_id"], "base_manifest_sha256": digest(base / "manifest.json"),
            "experiment": SESSION, "evaluation": {"scope": "Paired native reader checks", "session": SESSION},
            "artifact_origins": {**manifest.get("artifact_origins", {}),
                "runtime/legacy_supplier.py": (PROTOTYPE / "legacy_supplier.py").relative_to(ROOT).as_posix(),
                "runtime/supplier_input.py": "Bounded supplier router with legacy XML support"},
        }
        descriptor.pop("supersedes_release", None)
        seal(bundle, descriptor)
        return install(bundle, base.parent)


if __name__ == "__main__":
    print(build())
