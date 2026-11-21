"""Seal verified rated-mortise ranking on the independently tested interface package."""

from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from build_machine_candidate import change_once
from framework.methodology.state import ROOT, digest, read_json
from framework.release_management.releases import install, seal, verify


TASK = ROOT / "tasks/product-classification"
STORE = ROOT / ".artifacts/releases/product-classification"
SESSION = "teacher-two-minute-20261121"
PARENT = "v0.4.46-declared-interface-rc.1"
RELEASE = "v0.4.47-rated-mortise-rc.1"
TEST = TASK / "experiments/candidates/mortise-lock/test_rated_mortise.py"


def build():
    archive = read_json(TASK / f"experiments/evaluations/{SESSION}.json")
    scope = next(row for row in archive["rounds"] if row["round"] == 101)
    if (scope["status"] != "measured" or not scope.get("teacher_review")
            or scope["stage_totals"]["articles"] != 264
            or scope["stage_totals"].get("rated_mortise_possible_order_change")
            or scope["rated_mortise_fixture_scope"]["unsupported"]):
        raise ValueError("The complete reviewed scope must support candidate sealing")
    decision = read_json(TASK / f"experiments/release-decisions/{PARENT}.json")
    base = STORE / PARENT
    manifest = verify(base)
    checksum = digest(base / "manifest.json")
    if decision["manifest_sha256"] != checksum or decision["status"] != "verified_scoped_experimental":
        raise ValueError("The independently verified parent release changed")
    cfg = read_json(TASK / f"experiments/configs/{SESSION}-101.json")
    source = TASK / "tools/mortise_lock_search.py"
    if digest(source) != cfg["implementations"][source.relative_to(TASK).as_posix()]:
        raise ValueError("The reviewed lock evidence source changed")

    with TemporaryDirectory(dir=ROOT / ".artifacts") as staging:
        bundle = Path(staging) / RELEASE
        shutil.copytree(base, bundle, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        text = source.read_text()
        for dependency in ("certified_hardware", "explicit_review", "machine_function_search", "product_names"):
            text = change_once(text, f"from {dependency} import", f"from .{dependency} import")
        output = bundle / "runtime/mortise_lock_search.py"
        compile(text, str(output), "exec")
        output.write_text(text)
        classifier = bundle / "runtime/classifier.py"
        text = change_once(classifier.read_text(), "from .machine_function_search import MachineFunctionSearch\n",
                           "from .machine_function_search import MachineFunctionSearch\n"
                           "from .mortise_lock_search import MortiseLockSearch\n")
        text = change_once(text, "self.series_search = MachineFunctionSearch(self.catalog, self.search)",
                           "self.series_search = MortiseLockSearch(self.catalog, self.search, first=True, require_rating=True)")
        compile(text, str(classifier), "exec")
        classifier.write_text(text)
        shutil.copyfile(TEST, bundle / "tests" / TEST.name)
        origins = {**manifest.get("artifact_origins", {}),
                   "runtime/mortise_lock_search.py": source.relative_to(TASK).as_posix(),
                   "runtime/classifier.py": "Prioritize a physically corroborated rated mortise lock",
                   f"tests/{TEST.name}": TEST.relative_to(TASK).as_posix()}
        seal(bundle, {**manifest, "release_id": RELEASE, "status": "experimental",
                      "base_release": PARENT, "base_manifest_sha256": checksum,
                      "experiment": f"{SESSION}-102",
                      "evaluation": {"session": SESSION, "scope": "Explicit complete rated mortise lock subtype"},
                      "artifact_origins": origins})
        return install(bundle, STORE)


if __name__ == "__main__":
    print(build())
