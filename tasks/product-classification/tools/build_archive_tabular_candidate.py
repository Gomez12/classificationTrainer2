"""Seal the experimental bounded supplier-table ZIP reader."""

from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from build_machine_candidate import change_once
from framework.methodology.state import ROOT, digest, read_json
from framework.release_management.releases import install, seal, verify


TASK = Path(__file__).resolve().parents[1]
PROTOTYPE = TASK / "experiments/candidates/archive-tabular"
RELEASE = "v0.4.13-archive-tsv-rc.1"
BASE = "v0.4.12-cutting-tool-rc.1"
SESSION = "teacher-six-hour-20261120"
RUN = f"{SESSION}-01"
IMPORT = "from .tabular_supplier import supplier_columns, tabular_records\n"
MARKER = '        if suffix == ".xml" and is_supplier_xml(path):\n'
ROUTE = '''            with closing(archived_tabular_records(path)) as records:
                first = next(records, None)
                if first is not None:
                    yield first.product
                    for record in records:
                        yield record.product
                    return
'''
FILES = ("supplier_archive.py", "tabular_supplier.py", "test_archived_table.py")


def build():
    config = read_json(TASK / "experiments/configs" / f"{RUN}.json")
    for name in FILES:
        source = PROTOTYPE / name
        if digest(source) != config["implementations"][source.relative_to(TASK).as_posix()]:
            raise ValueError(f"Archive candidate source differs from {RUN}: {name}")
    base = ROOT / ".artifacts/releases/product-classification" / BASE
    manifest = verify(base)
    base_sha256 = digest(base / "manifest.json")
    if base_sha256 != config["reference"]["manifest_sha256"]:
        raise ValueError("The archive reader base changed")
    with TemporaryDirectory(dir=ROOT / ".artifacts") as scratch:
        bundle = Path(scratch) / RELEASE
        shutil.copytree(base, bundle, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        for name in FILES:
            directory = "tests" if name.startswith("test_") else "runtime"
            shutil.copy2(PROTOTYPE / name, bundle / directory / name)
        router = bundle / "runtime/supplier_input.py"
        code = change_once(router.read_text(), IMPORT,
                           "from .tabular_supplier import archived_tabular_records, supplier_columns, tabular_records\n")
        router.write_text(change_once(code, MARKER, ROUTE + MARKER))
        readme = bundle / "README.md"
        readme.write_text(
            "# Experimental supplier TSV archive candidate\n\n"
            "A local ZIP can contain one recognized supplier TXT or TSV table. The reader streams "
            "the UTF-8 rows within the supplier ZIP limits and retains physical row locators. "
            "Source classification columns are excluded from semantic evidence.\n\n" + readme.read_text()
        )
        descriptor = {
            **manifest, "release_id": RELEASE, "status": "experimental", "base_release": BASE,
            "base_manifest_sha256": base_sha256, "experiment": RUN,
            "evaluation": {"session": SESSION, "scope": "Streamed supplier table ingestion"},
            "artifact_origins": {**manifest.get("artifact_origins", {}),
                "runtime/supplier_input.py": "Sealed cutting-tool supplier router with the streamed TSV ZIP route",
                **{f"{'tests' if name.startswith('test_') else 'runtime'}/{name}": (PROTOTYPE / name).relative_to(TASK).as_posix()
                   for name in FILES},
            },
        }
        seal(bundle, descriptor)
        return install(bundle, base.parent)


if __name__ == "__main__":
    print(build())
