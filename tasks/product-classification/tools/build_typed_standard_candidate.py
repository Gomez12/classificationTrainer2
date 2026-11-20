"""Seal the evaluated structured-standard resolver with the pinned LFM fallback."""

from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from build_machine_candidate import ROOT, TASK, change_once
from build_standard_candidate import build as build_standard, bundle_source
from framework.methodology.state import digest, read_json
from framework.release_management.releases import install, seal, verify


SESSION = "teacher-broad-20261119"
EXPERIMENT = f"{SESSION}-63"
RELEASE = "v0.4.9-typed-standard-rc.1"
TEST = TASK / "experiments/candidates/standard-evidence/test_structured_standard.py"
HELPERS = {
    "structured_standard": ("explicit_review", "product_names", "standard_evidence",
                            "technical_retrieval", "typed_standard_gate"),
    "explicit_review": ("product_names",),
    "typed_standard_gate": ("explicit_review", "product_names", "role_retrieval",
                            "standard_evidence", "technical_retrieval"),
    "role_retrieval": ("catalog_retrieval", "product_names"),
    "catalog_retrieval": (),
}
RETAINED = {
    "product_names": (),
    "standard_evidence": ("direct_title", "product_names", "technical_retrieval"),
    "technical_retrieval": ("product_names",),
}


def build():
    experiment = read_json(TASK / "experiments/configs" / f"{EXPERIMENT}.json")
    evaluation = read_json(TASK / "experiments/evaluations" / f"{SESSION}.json")
    measured = next(run for run in evaluation["rounds"] if run["round"] == experiment["round"])
    if measured["status"] != "measured" or not measured.get("teacher_review"):
        raise ValueError("The resolver needs a completed Teacher review before sealing")
    base = ROOT / ".artifacts/releases/product-classification" / experiment["bundle"]
    if not base.is_dir():
        base = build_standard()
    manifest = verify(base)
    base_hash = digest(base / "manifest.json")
    if base_hash != measured["standalone_bundle"]["manifest_sha256"]:
        raise ValueError("The base package differs from the evaluated runtime")
    sources = {name: TASK / "tools" / f"{name}.py" for name in (*HELPERS, *RETAINED)}
    for source in sources.values():
        if digest(source) != experiment["implementations"][source.relative_to(TASK).as_posix()]:
            raise ValueError(f"Source differs from the evaluated resolver: {source.name}")

    with TemporaryDirectory(dir=ROOT / ".artifacts") as scratch:
        bundle = Path(scratch) / RELEASE
        shutil.copytree(base, bundle, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        runtime = bundle / "runtime"
        for name, dependencies in RETAINED.items():
            if (runtime / sources[name].name).read_text() != bundle_source(sources[name], dependencies):
                raise ValueError(f"Installed runtime differs from the evaluated helper: {name}")
        for name, dependencies in HELPERS.items():
            (runtime / sources[name].name).write_text(bundle_source(sources[name], dependencies))
        classifier = runtime / "classifier.py"
        imported = "from .standard_evidence import StandardEvidence\n"
        code = change_once(classifier.read_text(), imported,
                           imported + "from .structured_standard import StructuredStandard\n")
        slot = '        self.standard_evidence = StandardEvidence(self.catalog) if self.method == "semantic-fusion" else None\n'
        code = change_once(code, slot, slot +
                           '        self.structured_standard = StructuredStandard(self.catalog) if self.method == "semantic-fusion" else None\n')
        fallback = '                ("standard", lambda: self.standard_evidence.choose(product)),\n'
        classifier.write_text(change_once(code, fallback,
                              '                ("structured_standard", lambda: self.structured_standard.choose(product)),\n' + fallback))
        shutil.copy2(TEST, bundle / "tests")
        readme = bundle / "README.md"
        readme.write_text("# Experimental fastener standard candidate\n\n"
                          "This release checks explicitly corroborated DIN or ISO fastener standards against "
                          "the catalog, together with material, finish, drive and head evidence. Other inputs "
                          "use the existing classification path and pinned LFM3 fallback.\n\n" + readme.read_text())
        descriptor = {
            **manifest, "release_id": RELEASE, "status": "experimental", "base_release": manifest["release_id"],
            "base_manifest_sha256": base_hash, "experiment": EXPERIMENT,
            "evaluation": {"session": SESSION, "scope": "Typed fastener standards and multilingual regression"},
            "artifact_origins": {
                **manifest.get("artifact_origins", {}),
                **{f"runtime/{sources[name].name}": sources[name].relative_to(TASK).as_posix() for name in HELPERS},
                "runtime/classifier.py": "Sealed baseline with the evaluated structured-standard route",
                f"tests/{TEST.name}": TEST.relative_to(TASK).as_posix(),
            },
        }
        seal(bundle, descriptor)
        return install(bundle, base.parent)


if __name__ == "__main__":
    print(build())
