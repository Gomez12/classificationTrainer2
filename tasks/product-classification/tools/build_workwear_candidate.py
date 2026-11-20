"""Seal a scoped multilingual workwear candidate over the retained release."""

import argparse
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from build_machine_candidate import ROOT, TASK, change_once
from build_standard_candidate import build as build_standard, bundle_source
from framework.methodology.state import digest, read_json
from framework.release_management.releases import install, seal, verify


SESSION = "teacher-broad-20261119"
VERSIONS = {1: (22, "localized_workwear", "LocalizedWorkwear"),
            2: (24, "workwear_corroboration", "ConfirmedWorkwear")}
TOOLS = TASK / "tools"


def build(revision=1):
    number, module, resolver_type = VERSIONS[revision]
    release = f"v0.4.8-workwear-rc.{revision}"
    run = f"{SESSION}-{number:02}"
    experiment = read_json(TASK / "experiments/configs" / f"{run}.json")
    dependencies = {"localized_workwear.py": ("explicit_review", "textile_search"),
                    "explicit_review.py": ("product_names",)}
    if revision == 2:
        dependencies["workwear_corroboration.py"] = ("localized_workwear",)
    for dependency in (*dependencies, "textile_search.py", "product_names.py"):
        path = TOOLS / dependency
        if digest(path) != experiment["implementations"][path.relative_to(TASK).as_posix()]:
            raise ValueError(f"Source differs from the measured workwear policy: {dependency}")
    base = ROOT / ".artifacts/releases/product-classification" / experiment["bundle"]
    if not base.is_dir():
        base = build_standard()
    manifest = verify(base)
    with TemporaryDirectory(dir=ROOT / ".artifacts") as scratch:
        bundle = Path(scratch) / release
        shutil.copytree(base, bundle, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        runtime = bundle / "runtime"
        for name in ("product_names.py", "textile_search.py"):
            if digest(runtime / name) != digest(TOOLS / name):
                raise ValueError(f"Installed runtime helper differs from the measured source: {name}")
        for filename, imports in dependencies.items():
            (runtime / filename).write_text(bundle_source(TOOLS / filename, imports))
        classifier = runtime / "classifier.py"
        code = change_once(classifier.read_text(), "from .ingest import LANGUAGE_TAG\n",
                           f"from .ingest import LANGUAGE_TAG\nfrom .{module} import {resolver_type}\n")
        position = '        self.standard_evidence = StandardEvidence(self.catalog) if self.method == "semantic-fusion" else None\n'
        code = change_once(code, position, position +
                           f'        self.localized_workwear = {resolver_type}(self.catalog) if self.method == "semantic-fusion" else None\n')
        resolver = '                ("standard", lambda: self.standard_evidence.choose(product)),\n'
        code = change_once(code, resolver,
                           '                ("localized_workwear", lambda: self.localized_workwear.choose(product)),\n' + resolver)
        classifier.write_text(code)
        readme = bundle / "README.md"
        corroboration = ("The sold garment must also appear as the main role in a separate article field. "
                         if revision == 2 else "")
        readme.write_text("# Experimental localized workwear candidate\n\n"
                          "Official workwear labels are issued when the supplied garment name and the complete fiber "
                          "composition have one corresponding catalog leaf. " + corroboration +
                          "Ambiguous supply, conflicting composition "
                          "and unsupported specialist categories fall back to the regular runtime.\n\n" + readme.read_text())
        descriptor = {**manifest, "release_id": release, "status": "experimental", "base_release": manifest["release_id"],
                      "base_manifest_sha256": digest(base / "manifest.json"), "experiment": run,
                      "evaluation": {"session": SESSION, "scope": "Explicit multilingual workwear eligibility"},
                      "artifact_origins": {**manifest.get("artifact_origins", {}),
                          **{f"runtime/{name}": (TOOLS / name).relative_to(TASK).as_posix() for name in dependencies},
                          "runtime/classifier.py": "Sealed standard candidate with the measured scoped workwear resolver"}}
        seal(bundle, descriptor)
        return install(bundle, base.parent)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", type=int, choices=VERSIONS, default=1)
    print(build(parser.parse_args().revision))
