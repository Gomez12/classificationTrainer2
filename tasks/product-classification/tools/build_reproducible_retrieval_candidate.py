"""Seal experimental variants of deterministic terminology retrieval."""

import argparse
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
TIE_BAND_RELEASE = "v0.4.26-retrieval-cutoff-ties-rc.1"


def install_variant(base, manifest, fingerprint, release, experiment, old, new, scope):
    with TemporaryDirectory(dir=ROOT / ".artifacts") as temporary:
        bundle = Path(temporary) / release
        shutil.copytree(base, bundle, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        path = bundle / "runtime/retrieval.py"
        path.write_text(change_once(path.read_text(), old, new))
        seal(bundle, {**manifest, "release_id": release, "status": "experimental",
                      "base_release": manifest["release_id"],
                      "base_manifest_sha256": fingerprint, "experiment": f"{SESSION}-{experiment:02}",
                      "evaluation": {"session": SESSION, "scope": scope},
                      "artifact_origins": {**manifest.get("artifact_origins", {}),
                                           "runtime/retrieval.py": "Sealed reference with lexical tie ordering"}})
        return install(bundle, base.parent)


def measured_review(number):
    archive = read_json(TASK / "experiments/evaluations" / f"{SESSION}.json")
    row = next(item for item in archive["rounds"] if item["round"] == number)
    if row["status"] != "measured" or not row.get("teacher_review"):
        raise ValueError("This experiment requires a completed retrieval comparison review")
    return row


def build():
    earlier = measured_review(18)
    base = ROOT / ".artifacts/releases/product-classification" / BASE
    manifest = verify(base)
    fingerprint = digest(base / "manifest.json")
    if fingerprint != earlier["reference"]["manifest_sha256"]:
        raise ValueError("The measured reference changed")
    return install_variant(
        base, manifest, fingerprint, RELEASE, 19, "        for word, count in common.most_common(70):",
        "        ordered = sorted(common.items(), key=lambda item: (-item[1], item[0]))\n"
        "        for word, count in ordered[:70]:", "Tied terminology ordering across processes",
    )


def build_tie_band():
    earlier = measured_review(21)
    base = ROOT / ".artifacts/releases/product-classification" / RELEASE
    if not base.is_dir():
        base = build()
    manifest = verify(base)
    fingerprint = digest(base / "manifest.json")
    if fingerprint != earlier["challenger_bundle"]["manifest_sha256"]:
        raise ValueError("The measured deterministic reference changed")
    return install_variant(
        base, manifest, fingerprint, TIE_BAND_RELEASE, 22, "        for word, count in ordered[:70]:",
        "        cutoff = ordered[min(69, len(ordered) - 1)][1] if ordered else 0\n"
        "        for word, count in ordered:\n"
        "            if count < cutoff:\n"
        "                break", "Include equal character-overlap counts at the deterministic cutoff",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-cutoff-ties", action="store_true")
    args = parser.parse_args()
    print(build_tie_band() if args.include_cutoff_ties else build())
