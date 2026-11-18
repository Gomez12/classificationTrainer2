"""Reproduce the standalone supplier-streaming experimental bundle."""

import argparse
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

TASK = Path(__file__).resolve().parents[1]
ROOT = TASK.parents[1]
sys.path.insert(0, str(ROOT))

from framework.methodology.state import digest
from framework.release_management.releases import install, seal, verify


BASE = TASK / "deliverables/agenttrained"
OVERLAY = TASK / "experiments/candidates/streaming/supplier_input.py"
ADAPTERS = TASK / "tools/dirty_adapters.py"
RELEASE = "v0.2.0-streaming-rc.1"
ORIGINAL_READER = '''        try:
            with Path(args.input).open("rb") as stream:
                raw = stream.read(MAX_FILE + 1)
        except OSError:
            products = [Product(source, "$", None, None, "", "und", "input_unreadable")]
        else:
            products = safe_parse(raw, source, suffix)
'''


def build():
    manifest = verify(BASE)
    store = ROOT / ".artifacts/releases/product-classification"
    with TemporaryDirectory(dir=ROOT / ".artifacts") as temporary:
        bundle = Path(temporary) / RELEASE
        shutil.copytree(BASE, bundle, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        runtime = bundle / "runtime"
        shutil.copyfile(OVERLAY, runtime / "supplier_input.py")
        shutil.copyfile(ADAPTERS, runtime / "supplier_adapters.py")
        entrypoint = runtime / "cli.py"
        original = entrypoint.read_text()
        if original.count(ORIGINAL_READER) != 1:
            raise ValueError("The base input reader changed. Review candidate compatibility.")
        entrypoint.write_text(original.replace(
            "from .ingest import LANGUAGE_TAG, Product, safe_parse",
            "from .ingest import LANGUAGE_TAG, safe_parse\nfrom .supplier_input import iter_file_products",
        ).replace(ORIGINAL_READER, "        products = iter_file_products(Path(args.input), suffix)\n"))
        guide = bundle / "README.md"
        previous_guide = guide.read_text()
        guide.write_text(
            "# Supplier-streaming experimental candidate\n\n"
            "This bundle adds input dispatch for EZ-base WebshopXML and supplier XLSX exports. "
            "It uses the base release's model and classification policy. "
            "The package is maintained separately for experimentation.\n\n" + previous_guide
        )
        descriptor = {
            **manifest, "release_id": RELEASE, "status": "experimental",
            "base_release": manifest["release_id"],
            "base_manifest_sha256": digest(BASE / "manifest.json"),
            "artifact_origins": {
                **manifest.get("artifact_origins", {}),
                "runtime/supplier_adapters.py": "tasks/product-classification/tools/dirty_adapters.py",
                "runtime/supplier_input.py": "task experimental supplier-input overlay",
                "runtime/cli.py": "base execution contract with supplier file dispatch",
            },
        }
        seal(bundle, descriptor)
        return install(bundle, store)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    print(build())
