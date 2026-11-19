"""Compare the sealed supplier ZIP readers on checksum-pinned raw files."""

import argparse
from contextlib import closing
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from importlib import import_module
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
import subprocess
import sys
from time import monotonic

from build_archive_candidate import ROOT, TASK, build
from build_supplier_candidate import RELEASE as BASE_RELEASE
from framework.experiments.runner import now
from framework.methodology.state import digest, read_json, write_json
from framework.release_management.releases import verify
from long_trial import page


def reader(bundle, module_name):
    runtime = bundle / "runtime"
    spec = spec_from_file_location(module_name, runtime / "__init__.py", submodule_search_locations=[str(runtime)])
    module = module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return import_module(f"{module_name}.supplier_input").iter_file_products


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    spec = read_json(args.spec)
    folder = args.spec.parent
    session = read_json(folder / "progress.json")
    number = spec["round"]
    report = TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html"
    prepared = read_json(TASK / "experiments/sessions" / f"{spec['session']}-start.json")
    wall_deadline = datetime.fromisoformat(spec["wall_deadline"])
    current = {
        "round": number, "hypothesis": spec["hypothesis"], "status": "running", "started_at": now(),
        "metrics": {}, "ingestion": {},
    }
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
        page(report, session, current)

    checkpoint("Verifying both bundles and the portable archive tests", True)
    candidate = build()
    base = candidate.parent / BASE_RELEASE
    manifest = verify(candidate)
    verify(base)
    current["standalone_bundle"] = {
        "release_id": manifest["release_id"], "path": candidate.relative_to(ROOT).as_posix(),
        "manifest_sha256": digest(candidate / "manifest.json"),
    }
    subprocess.run([sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests"], cwd=candidate, check=True)
    current["standalone_bundle"]["portable_tests"] = "passed"
    baseline = reader(base, "archive_base_runtime")
    stream = reader(candidate, "archive_candidate_runtime")
    for name, design in spec["archives"].items():
        if Path(name).name != name:
            raise ValueError("Invalid DirtyInput filename")
        path = TASK / "input/DirtyInputData" / name
        checksum = digest(path)
        if checksum != prepared["input_fingerprints"][f"DirtyInputData/{name}"]:
            raise ValueError("The archive differs from the session snapshot")
        expected, limit = design["expected"], design.get("limit")
        row = {
            "expected": expected, "target": limit or expected, "base_identified": 0, "streamed": 0, "identified": 0,
            "sampled": 0, "errors": 0, "missing_evidence": 0, "source_sha256": checksum, "complete": False,
        }
        current["ingestion"][name] = row
        with closing(baseline(path, ".zip")) as products:
            reference = list(products)
        row["base_identified"] = sum(bool(article.product_id) for article in reference)
        row["base_reasons"] = [article.reason for article in reference if article.reason]
        key_digest = sha256()
        started = monotonic()
        with closing(stream(path, ".zip")) as products:
            while available() and (limit is None or row["streamed"] < limit):
                article = next(products, None)
                if article is None:
                    row["complete"] = row["streamed"] == expected and row["errors"] == 0
                    break
                if article.reason:
                    row["errors"] += 1
                    row["reader_reason"] = article.reason
                    continue
                row["streamed"] += 1
                if (not article.product_id or article.language != design["language"]
                        or not article.source.startswith(f"{name}!")
                        or article.location != f"article:{row['streamed']}"):
                    raise ValueError("Streaming altered an article identifier, locale or source locator")
                row["identified"] += 1
                row["missing_evidence"] += not bool(article.evidence)
                key_digest.update(f"{article.location}\t{article.product_id}\n".encode())
                if row["streamed"] % 500 == 0:
                    checkpoint(f"Reading {name} · {row['streamed']:,} identified articles")
        row["seconds"] = monotonic() - started
        row["identifier_stream_sha256"] = key_digest.hexdigest()
        row["target_met"] = row["streamed"] == row["target"] and row["errors"] == 0
        checkpoint(f"Saved {name} ingestion measurements", True)
    status = "measured" if all(row["target_met"] for row in current["ingestion"].values()) else "partial"
    current.update(status=status, finished_at=now())
    checkpoint("Saved paired archive ingestion results", True)


if __name__ == "__main__":
    main()
