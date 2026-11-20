"""Seal a test candidate with deterministic selection of tied terminology."""

from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from build_machine_candidate import change_once
from framework.methodology.state import ROOT, digest, read_json
from framework.release_management.releases import install, seal, verify


TASK = Path(__file__).resolve().parents[1]
SESSION = "teacher-four-hour-20261120"
BASE = "v0.4.19-xml-standard-review-rc.1"
RELEASE = "v0.4.25-reproducible-retrieval-rc.1"


def build():
    archive = read_json(TASK / "experiments/evaluations" / f"{SESSION}.json")
    earlier = next(row for row in archive["rounds"] if row["round"] == 18)
    if earlier["status"] != "measured" or not earlier.get("teacher_review"):
        raise ValueError("This experiment requires a reviewed cross-process discrepancy")
    base = ROOT / ".artifacts/releases/product-classification" / BASE
    manifest = verify(base)
    fingerprint = digest(base / "manifest.json")
    if fingerprint != earlier["reference"]["manifest_sha256"]:
        raise ValueError("The measured reference changed")
    with TemporaryDirectory(dir=ROOT / ".artifacts") as temporary:
        bundle = Path(temporary) / RELEASE
        shutil.copytree(base, bundle, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        path = bundle / "runtime/retrieval.py"
        path.write_text(change_once(
            path.read_text(), "        for word, count in common.most_common(70):",
            "        ordered = sorted(common.items(), key=lambda item: (-item[1], item[0]))\n"
            "        for word, count in ordered[:70]:",
        ))
        seal(bundle, {**manifest, "release_id": RELEASE, "status": "experimental", "base_release": BASE,
                      "base_manifest_sha256": fingerprint, "experiment": f"{SESSION}-19",
                      "evaluation": {"session": SESSION, "scope": "Tied terminology ordering across processes"},
                      "artifact_origins": {**manifest.get("artifact_origins", {}),
                                           "runtime/retrieval.py": "Sealed reference with lexical tie ordering"}})
        return install(bundle, base.parent)


if __name__ == "__main__":
    print(build())
