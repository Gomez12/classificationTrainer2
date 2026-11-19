"""Build the sealed supplier TSV candidate over the legacy XML bundle."""

from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from build_native_candidate import PROTOTYPE, ROOT, SESSION, build as build_legacy
from framework.methodology.state import digest
from framework.release_management.releases import install, seal, verify


RELEASE = "v0.4.4-native-rc.2"
IMPORT = "from .ingest import Product, safe_parse\n"
MARKER = '        with path.open("rb") as stream:\n'
TABULAR_ROUTE = '''        if suffix in {".txt", ".tsv"} and (headers := supplier_columns(path)):
            records = tabular_records(path, headers)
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
    base = build_legacy()
    manifest = verify(base)
    with TemporaryDirectory(dir=ROOT / ".artifacts") as scratch:
        bundle = Path(scratch) / RELEASE
        shutil.copytree(base, bundle, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        runtime = bundle / "runtime"
        shutil.copy2(PROTOTYPE / "tabular_supplier.py", runtime)
        shutil.copy2(PROTOTYPE / "test_tabular_supplier.py", bundle / "tests")
        router = runtime / "supplier_input.py"
        source = router.read_text()
        if source.count(IMPORT) != 1 or source.count(MARKER) != 1:
            raise ValueError("Unexpected supplier router")
        router.write_text(source.replace(IMPORT, IMPORT + "from .tabular_supplier import supplier_columns, tabular_records\n")
                          .replace(MARKER, TABULAR_ROUTE + MARKER))
        readme = bundle / "README.md"
        readme.write_text(
            "# Experimental streamed supplier table candidate\n\n"
            "UTF-8 supplier TSV exports can be opened from local .txt or .tsv files. "
            "Supplier article IDs and physical row locators are preserved.\n\n" + readme.read_text()
        )
        descriptor = {
            **manifest, "release_id": RELEASE, "base_release": manifest["release_id"],
            "base_manifest_sha256": digest(base / "manifest.json"),
            "experiment": SESSION, "evaluation": {"scope": "Paired native reader checks", "session": SESSION},
            "artifact_origins": {**manifest.get("artifact_origins", {}),
                "runtime/tabular_supplier.py": (PROTOTYPE / "tabular_supplier.py").relative_to(ROOT).as_posix(),
                "runtime/supplier_input.py": "Bounded supplier router with legacy XML and TSV support"},
        }
        seal(bundle, descriptor)
        return install(bundle, base.parent)


if __name__ == "__main__":
    print(build())
