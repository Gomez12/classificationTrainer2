"""Seal a supplier-table parser that keeps article metadata and properties distinct."""

from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from build_article_series_candidate import RELEASE as BASE, build as build_series
from build_machine_candidate import change_once
from framework.methodology.state import ROOT, digest, read_json
from framework.release_management.releases import install, seal, verify


TASK = Path(__file__).resolve().parents[1]
SESSION = "teacher-six-hour-20261120"
RUN = f"{SESSION}-15"
RELEASE = "v0.4.15-table-provenance-rc.1"
TEST = TASK / "experiments/candidates/archive-tabular/test_table_provenance.py"


def build():
    config = read_json(TASK / "experiments/configs" / f"{RUN}.json")
    for source in (Path(__file__).resolve(), TEST):
        if digest(source) != config["implementations"][source.relative_to(TASK).as_posix()]:
            raise ValueError(f"The table provenance source differs from the selected experiment: {source.name}")
    base = ROOT / ".artifacts/releases/product-classification" / BASE
    if not base.is_dir():
        base = build_series()
    manifest = verify(base)
    base_hash = digest(base / "manifest.json")
    if base_hash != config["reference"]["manifest_sha256"]:
        raise ValueError("The source series package changed")

    with TemporaryDirectory(dir=ROOT / ".artifacts") as scratch:
        package = Path(scratch) / RELEASE
        shutil.copytree(base, package, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        parser = package / "runtime/tabular_supplier.py"
        text = change_once(parser.read_text(), "from .ingest import Product, normalized\n",
                           "from .ingest import LANGUAGE_KEYS, PRODUCT_KEYS, SUPPLIER_KEYS, Product, key, normalized\n")
        text = change_once(text, "\n\n\ndef split_row(line):",
                           "\nRESERVED_FIELDS = LANGUAGE_KEYS | PRODUCT_KEYS | SUPPLIER_KEYS | {key(field) for field in FIELDS}"
                           "\n\n\ndef split_row(line):")
        text = change_once(text, "            if label and value:\n",
                           "            if label and value:\n"
                           "                if key(label) in RESERVED_FIELDS:\n"
                           '                    label = f"Product property {label}"\n')
        parser.write_text(text)
        shutil.copy2(TEST, package / "tests")
        readme = package / "README.md"
        readme.write_text(
            "# Experimental supplier-table field provenance candidate\n\n"
            "Supplier property columns preserve their values as product evidence. The original "
            "article identifier, supplier identifier and structural fields come from the table columns. "
            "Description language detection uses normalized evidence.\n\n" + readme.read_text()
        )
        seal(package, {
            **manifest, "release_id": RELEASE, "status": "experimental", "base_release": BASE,
            "base_manifest_sha256": base_hash, "experiment": RUN,
            "evaluation": {"session": SESSION, "scope": "Full supplier table metadata and identifier integrity"},
            "artifact_origins": {
                **manifest.get("artifact_origins", {}),
                "runtime/tabular_supplier.py": Path(__file__).resolve().relative_to(TASK).as_posix(),
                f"tests/{TEST.name}": TEST.relative_to(TASK).as_posix(),
            },
        })
        return install(package, base.parent)


if __name__ == "__main__":
    print(build())
