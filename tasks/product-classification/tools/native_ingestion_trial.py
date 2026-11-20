"""Measure matched file ingestion against a sealed supplier reader."""

import argparse
from collections import Counter
from contextlib import closing
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
import subprocess
import sys
from time import monotonic

from archive_trial import reader
from build_native_candidate import ROOT, TASK, build
from build_tabular_candidate import RELEASE as TABULAR_RELEASE, build as build_tabular
from framework.experiments.runner import now
from framework.methodology.state import digest, identifier, read_json, write_json
from framework.release_management.releases import verify
from long_trial import page


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    spec = read_json(args.spec)
    folder = args.spec.parent
    session_id = identifier(spec["session"])
    number = spec["round"]
    progress = read_json(folder / "progress.json")
    report = TASK / "deliverables/CurrentState" / f"session-{session_id}.html"
    start = read_json(TASK / "experiments/sessions" / f"{session_id}-start.json")
    wall_deadline = datetime.fromisoformat(spec["wall_deadline"])
    current = {"round": number, "hypothesis": spec["hypothesis"], "status": "running", "started_at": now(),
               "metrics": {}, "ingestion": {}, "device": "cpu"}
    last_update = 0.0

    def available():
        return (monotonic() < args.deadline - 20
                and datetime.now(timezone.utc) < wall_deadline - timedelta(seconds=20))

    def checkpoint(phase, force=False):
        nonlocal last_update
        if not force and monotonic() - last_update < 10:
            return
        last_update = monotonic()
        current.update(phase=phase, updated_at=now(),
                       peak_process_rss_bytes=getrusage(RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024))
        write_json(folder / f"result-{number:02}.json", current)
        page(report, progress, current)

    checkpoint("Verifying the reference and candidate bundles", True)
    if candidate_id := spec.get("candidate_bundle"):
        candidate = ROOT / ".artifacts/releases/product-classification" / identifier(candidate_id)
    else:
        candidate = build_tabular() if spec["challenger"]["release"] == TABULAR_RELEASE else build()
    base = candidate.parent / identifier(spec["reference"]["release"])
    manifest = verify(candidate)
    verify(base)
    if manifest["release_id"] != spec["challenger"]["release"]:
        raise ValueError("Unexpected candidate release")
    if (expected_hash := spec["reference"].get("manifest_sha256")) and digest(base / "manifest.json") != expected_hash:
        raise ValueError("The reference reader differs from the approved bundle")
    current["standalone_bundle"] = {
        "release_id": manifest["release_id"], "path": candidate.relative_to(ROOT).as_posix(),
        "manifest_sha256": digest(candidate / "manifest.json"),
    }
    subprocess.run([sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests"], cwd=candidate, check=True)
    current["standalone_bundle"]["portable_tests"] = "passed"
    prior = reader(base, "native_ingestion_base")
    stream = reader(candidate, "native_ingestion_candidate")
    for name, spec_source in spec["sources"].items():
        if Path(name).name != name:
            raise ValueError("Invalid source file name")
        file = TASK / "input/DirtyInputData" / name
        checksum = digest(file)
        if checksum != start["input_fingerprints"][f"DirtyInputData/{name}"]:
            raise ValueError("Source input changed")
        expected = spec_source["expected"]
        row = {"expected": expected, "target": expected, "base_identified": 0, "streamed": 0, "identified": 0,
               "sampled": 0, "errors": 0, "missing_evidence": 0, "complete": False, "source_sha256": checksum}
        current["ingestion"][name] = row
        before = Counter()
        with closing(prior(file, file.suffix.lower())) as products:
            for entry in products:
                if not available():
                    break
                row["base_identified"] += bool(entry.product_id)
                if entry.reason:
                    before[entry.reason] += 1
        row["base_reasons"] = dict(before)
        started = monotonic()
        trace = sha256()
        unique_ids = set()
        languages = Counter()
        failures = Counter()
        last_locator = 0
        with closing(stream(file, file.suffix.lower())) as products:
            while available():
                entry = next(products, None)
                if entry is None:
                    row["complete"] = row["streamed"] == expected and row["errors"] == 0
                    break
                if entry.reason:
                    row["errors"] += 1
                    failures[entry.reason] += 1
                    continue
                row["streamed"] += 1
                row["identified"] += bool(entry.product_id)
                row["missing_evidence"] += not bool(entry.evidence)
                prefix, _, position = entry.location.partition(":")
                if (entry.source != spec_source.get("source_name", name) or prefix != spec_source["locator"] or not position.isdecimal()
                        or int(position) <= last_locator):
                    raise ValueError("The candidate lost source or record locator")
                last_locator = int(position)
                unique_ids.add(entry.product_id)
                languages[entry.language] += 1
                trace.update(f"{entry.location}\t{entry.product_id}\n".encode())
                if row["streamed"] % 500 == 0:
                    checkpoint(f"Reading {name} · {row['identified']:,} identified records")
        row.update(seconds=monotonic() - started, unique_product_ids=len(unique_ids), languages=dict(languages),
                   errors_by_reason=dict(failures), identifier_stream_sha256=trace.hexdigest())
        if row["complete"] and row["identified"] != expected:
            raise ValueError("The candidate failed to identify every article")
        checkpoint(f"Saved native ingestion measurements for {name}", True)
    current.update(status="measured" if all(row["complete"] for row in current["ingestion"].values()) else "partial",
                   finished_at=now())
    checkpoint("Saved the paired native reader comparison", True)


if __name__ == "__main__":
    main()
