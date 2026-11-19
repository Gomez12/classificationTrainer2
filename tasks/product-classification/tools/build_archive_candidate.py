"""Install an experimental streaming ZIP bundle over the supplier release."""

import argparse
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from build_supplier_candidate import build as build_supplier
from framework.methodology.state import ROOT, digest
from framework.release_management.releases import install, seal, verify


TASK = Path(__file__).resolve().parents[1]
RELEASE = "v0.4.3-archive-rc.1"
RECOVERY_RELEASE = "v0.4.3-archive-rc.2"
SESSION = "teacher-breadth-20261119"
PROTOTYPE = TASK / "experiments/candidates/archive-streaming"
IMPORT = "from .archives import MAX_FILE, spreadsheet\n"
ROUTE = '        if suffix == ".xml" and is_supplier_xml(path):\n'
ARCHIVE_ROUTE = '''        if suffix == ".zip":
            with webshop_member(path) as payload:
                if payload:
                    products = archived_products(*payload)
                    first = next(products, None)
                    if first is None:
                        yield Product(path.name, "$", None, None, "", "und", "no_product_records")
                    else:
                        yield first
                        yield from products
                    return
'''


def build(*, recover_invalid_archive=False):
    previous = build_supplier()
    manifest = verify(previous)
    release_id = RECOVERY_RELEASE if recover_invalid_archive else RELEASE
    with TemporaryDirectory(dir=ROOT / ".artifacts") as directory:
        bundle = Path(directory) / release_id
        shutil.copytree(previous, bundle, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        runtime = bundle / "runtime"
        shutil.copy2(PROTOTYPE / "supplier_archive.py", runtime)
        shutil.copy2(PROTOTYPE / "test_supplier_archive.py", bundle / "tests")
        router = runtime / "supplier_input.py"
        code = router.read_text()
        if code.count(IMPORT) != 1 or code.count(ROUTE) != 1:
            raise ValueError("Unexpected supplier router version")
        # Unsupported ZIP compression implementations are reported through the normal input contract.
        code = code.replace("except (BadZipFile,", "except (NotImplementedError, BadZipFile,")
        if recover_invalid_archive:
            code = code.replace("from zipfile import BadZipFile\n",
                                "from zipfile import BadZipFile\nfrom zlib import error as DeflateError\n")
            code = code.replace("except (NotImplementedError, BadZipFile,",
                                "except (EOFError, DeflateError, NotImplementedError, BadZipFile,")
            shutil.copy2(PROTOTYPE / "test_archive_recovery.py", bundle / "tests")
        router.write_text(code.replace(IMPORT, IMPORT + "from .supplier_archive import archived_products, webshop_member\n")
                          .replace(ROUTE, ARCHIVE_ROUTE + ROUTE))
        readme = bundle / "README.md"
        readme.write_text(
            "# Experimental WebshopXML archive candidate\n\n"
            "Pass a local ZIP containing one WebshopXML file via the normal file input. "
            "The XML streams directly from the archive within explicit compressed and expanded size limits. "
            "The source path retains the archive member name. Standard input retains its existing limits.\n\n"
            + readme.read_text()
        )
        descriptor = {
            **manifest, "release_id": release_id, "status": "experimental",
            "base_release": manifest["release_id"], "base_manifest_sha256": digest(previous / "manifest.json"),
            "experiment": SESSION,
            "evaluation": {"scope": "Archive ingestion and matched runtime checks", "session": SESSION},
            "artifact_origins": {
                **manifest.get("artifact_origins", {}),
                "runtime/supplier_archive.py": (PROTOTYPE / "supplier_archive.py").relative_to(ROOT).as_posix(),
                "runtime/supplier_input.py": "Supplier router with the bounded WebshopXML archive route",
            },
        }
        if recover_invalid_archive:
            descriptor["supersedes_release"] = RELEASE
            descriptor["artifact_origins"]["tests/test_archive_recovery.py"] = (
                PROTOTYPE / "test_archive_recovery.py"
            ).relative_to(ROOT).as_posix()
        descriptor.pop("sealed_at", None)
        seal(bundle, descriptor)
        return install(bundle, previous.parent)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recover-invalid-archive", action="store_true")
    print(build(recover_invalid_archive=parser.parse_args().recover_invalid_archive))
