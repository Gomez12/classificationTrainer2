"""Verify a single standalone candidate across the full source inventory."""

import argparse
from collections import Counter
from contextlib import closing
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from importlib import import_module
from itertools import zip_longest
import json
from pathlib import Path
from random import Random
from resource import RUSAGE_SELF, getrusage
from statistics import median
import subprocess
import sys
from time import monotonic

from archive_trial import reader
from build_native_candidate import ROOT, TASK
from build_tabular_candidate import build
from framework.experiments.runner import now
from framework.methodology.state import digest, read_json, write_json
from framework.release_management.releases import verify
from long_trial import page
from title_trial import predicted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    spec = read_json(args.spec)
    folder = args.spec.parent
    session_id, number = spec["session"], spec["round"]
    progress = read_json(folder / "progress.json")
    report = TASK / "deliverables/CurrentState" / f"session-{session_id}.html"
    sources = read_json(TASK / "experiments/sessions" / f"{session_id}-start.json")["source_profile"]
    wall_deadline = datetime.fromisoformat(spec["wall_deadline"])
    current = {"round": number, "hypothesis": spec["hypothesis"], "status": "running", "started_at": now(),
               "metrics": {}, "ingestion": {}}
    last_update = 0.0
    outcomes = Counter()
    latencies = []

    def available():
        return (monotonic() < args.deadline - 20
                and datetime.now(timezone.utc) < wall_deadline - timedelta(seconds=20))

    def checkpoint(phase, force=False):
        nonlocal last_update
        if not force and monotonic() - last_update < 10:
            return
        last_update = monotonic()
        current.update(phase=phase, updated_at=now(), metrics={"challenger": {
            "extra": {"cases": sum(outcomes.values()), **outcomes},
            "median_latency_seconds": median(latencies) if latencies else None}})
        current["peak_process_rss_bytes"] = getrusage(RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
        write_json(folder / f"result-{number:02}.json", current)
        page(report, progress, current)

    checkpoint("Verifying the integrated standalone candidate", True)
    bundle = build()
    manifest = verify(bundle)
    current["standalone_bundle"] = {
        "release_id": manifest["release_id"], "path": bundle.relative_to(ROOT).as_posix(),
        "manifest_sha256": digest(bundle / "manifest.json"),
    }
    subprocess.run([sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests"], cwd=bundle, check=True)
    current["standalone_bundle"]["portable_tests"] = "passed"
    stream = reader(bundle, "integrated_trial_runtime")
    reservoirs = []
    count_per_source = spec["sample_per_source"]
    for name in spec["order"]:
        if not available():
            break
        if Path(name).name != name:
            raise ValueError("Invalid DirtyInput filename")
        source = sources[name]
        file = TASK / "input/DirtyInputData" / name
        checksum = digest(file)
        if checksum != source["sha256"]:
            raise ValueError("Source changed")
        row = {"expected": source["articles"], "base_identified": spec["recorded_base_identifiers"][name],
               "streamed": 0, "identified": 0, "sampled": 0, "errors": 0, "complete": False,
               "source_sha256": checksum, "recorded_reference": True}
        current["ingestion"][name] = row
        trace = sha256()
        rng = Random(f"{spec['sample_seed']}/{name}")
        reservoir = []
        began = monotonic()
        with closing(stream(file, file.suffix.lower())) as products:
            while available():
                entry = next(products, None)
                if entry is None:
                    row["complete"] = row["identified"] == source["articles"] and row["errors"] == 0
                    break
                row["streamed"] += 1
                if entry.reason:
                    row["errors"] += 1
                    continue
                if (not entry.product_id or not entry.location
                        or not (entry.source == name or entry.source.startswith(f"{name}!"))):
                    raise ValueError("The candidate lost the source, identifier or source locator")
                row["identified"] += 1
                trace.update(f"{entry.location}\t{entry.product_id}\n".encode())
                if len(reservoir) < count_per_source:
                    reservoir.append(entry)
                else:
                    index = rng.randrange(row["identified"])
                    if index < count_per_source:
                        reservoir[index] = entry
                if row["streamed"] % 2000 == 0:
                    checkpoint(f"Streaming {name} · {row['identified']:,}/{source['articles']:,}")
        row.update(seconds=monotonic() - began, identifier_stream_sha256=trace.hexdigest())
        reservoirs.append(reservoir)
        checkpoint(f"Saved integrated ingestion for {name}", True)
    sample_finish = True
    if any(reservoirs) and available():
        engine = import_module("integrated_trial_runtime.classifier").Classifier(bundle, args.model_dir)
        engine.warm()
        current["device"] = engine.model.device
        out = folder / f"native-output-{number:02}.jsonl"
        with out.open("x", encoding="utf-8") as output:
            for group in zip_longest(*reservoirs):
                if not available():
                    sample_finish = False
                    break
                for entry in filter(None, group):
                    result, details = engine.classify(entry)
                    status, leaf = predicted(result)
                    item = result["Classification"][0]
                    if (result["ProductId"] != entry.product_id or result["Source"]["Locator"] != entry.location
                            or result["ReleaseVersion"] != manifest["release_id"]):
                        raise ValueError("The standalone CLI contract changed identity or release")
                    if leaf and engine.catalog.result(leaf, item["EzBaseClassification"]["DescriptionLanguage"]) != item["EzBaseClassification"]:
                        raise ValueError("The prediction conflicts with the active catalog")
                    outcomes[status] += 1
                    latencies.append(details["seconds"])
                    current["ingestion"][entry.source.split("!", 1)[0]]["sampled"] += 1
                    output.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
                    checkpoint("Validating the standalone output on the sampled native records")
        current["output_artifact"] = {"path": out.relative_to(ROOT).as_posix(), "sha256": digest(out)}
    else:
        sample_finish = False
    complete = (list(current["ingestion"]) == spec["order"] and sample_finish
                and all(row["complete"] for row in current["ingestion"].values()))
    current.update(status="measured" if complete else "partial", finished_at=now())
    checkpoint("Saved integrated reader counts and standalone output checks", True)


if __name__ == "__main__":
    main()
