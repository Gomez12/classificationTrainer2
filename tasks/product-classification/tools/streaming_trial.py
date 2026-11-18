"""Measure file ingestion and sample classification in the standalone streaming candidate."""

import argparse
from collections import Counter
from itertools import zip_longest
from pathlib import Path
import random
from resource import getrusage, RUSAGE_SELF
from statistics import median
import subprocess
import sys
from time import monotonic, perf_counter

from build_streaming_candidate import BASE, ROOT, TASK, build
from framework.experiments.runner import now
from framework.methodology.state import digest, read_json, write_json
from framework.release_management.releases import verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    config = read_json(args.spec)
    folder = args.spec.parent
    number = config["round"]
    progress = read_json(folder / "progress.json")
    candidate = build()
    manifest = verify(candidate)
    sys.path.insert(0, str(candidate))
    from runtime.archives import MAX_FILE
    from runtime.classifier import Classifier
    from runtime.ingest import safe_parse
    from runtime.supplier_input import iter_file_products
    from long_trial import page

    report = TASK / "deliverables/CurrentState" / f"session-{config['session']}.html"
    current = {
        "round": number, "hypothesis": config["hypothesis"], "status": "running",
        "started_at": now(), "metrics": {}, "ingestion": {},
        "experimental_bundle": {
            "path": candidate.relative_to(ROOT).as_posix(), "release_id": manifest["release_id"],
            "manifest_sha256": digest(candidate / "manifest.json"),
        },
    }
    last_update = 0.0
    status_counts = Counter()
    latencies = []

    def checkpoint(phase, force=False):
        nonlocal last_update
        if not force and monotonic() - last_update < 10:
            return
        last_update = monotonic()
        current.update(
            phase=phase, updated_at=now(),
            peak_process_rss_bytes=getrusage(RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024),
        )
        current["metrics"]["challenger"] = {
            "extra": {"cases": sum(status_counts.values()), **status_counts},
            "median_latency_seconds": median(latencies) if latencies else None,
        }
        write_json(folder / f"result-{number:02}.json", current)
        page(report, progress, current)

    checkpoint("Verifying the isolated candidate and base release", True)
    for bundle in (BASE, candidate):
        verify(bundle)
    subprocess.run([sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests"], cwd=candidate, check=True)
    current["standalone_regression_tests"] = "passed"
    files = sorted(path for path in (TASK / "input/DirtyInputData").iterdir()
                   if path.is_file() and not path.name.startswith("."))
    previous = read_json(TASK / "experiments/evaluations/dirty-inputs-20261118.json")
    prepared = read_json(TASK / "experiments/sessions" / f"{config['session']}-start.json")
    reservoirs = []
    for path in files:
        if digest(path) != prepared["input_fingerprints"][f"DirtyInputData/{path.name}"]:
            raise ValueError(f"Input changed during the session: {path.name}")
        source = previous["files"][path.name]
        with path.open("rb") as source_stream:
            original = list(safe_parse(source_stream.read(MAX_FILE + 1), path.name, path.suffix.lower()))
        counts = {
            "base_outputs": len(original), "base_identified": sum(row.product_id is not None for row in original),
            "expected": source["articles"], "streamed": 0, "identified": 0, "sampled": 0,
        }
        current["ingestion"][path.name] = counts
        rng = random.Random(18034)
        sample = []
        start = perf_counter()
        for row in iter_file_products(path, path.suffix.lower()):
            counts["streamed"] += 1
            if row.product_id and not row.reason:
                counts["identified"] += 1
                if len(sample) < 280:
                    sample.append(row)
                else:
                    draw = rng.randrange(counts["identified"])
                    if draw < len(sample):
                        sample[draw] = row
            if counts["streamed"] % 1000 == 0:
                checkpoint(f"Streaming {path.name}")
        counts["seconds"] = perf_counter() - start
        counts["complete"] = counts["streamed"] == counts["identified"] == counts["expected"]
        reservoirs.append(sample)
        checkpoint(f"Finished streaming {path.name}", True)

    engine = Classifier(candidate, args.model_dir)
    engine.warm()
    current["device"] = engine.model.device
    for group in zip_longest(*reservoirs):
        for record in group:
            if record is None:
                continue
            if monotonic() >= args.deadline - 16:
                current.update(status="measured", finished_at=now())
                checkpoint("Saved streaming and schema measurements", True)
                return
            result, details = engine.classify(record)
            entry = result["Classification"][0]
            payload = entry["EzBaseClassification"]
            if payload:
                leaf = "/".join(payload[f"Classification{level}Id"] for level in range(1, 5))
                assert payload == engine.catalog.result(leaf, payload["DescriptionLanguage"])
            if result["ProductId"] != record.product_id or result["ReleaseVersion"] != manifest["release_id"]:
                raise ValueError("The standalone classifier altered record identity or release identity")
            status_counts[entry["Status"]] += 1
            latencies.append(details["seconds"])
            current["ingestion"][record.source]["sampled"] += 1
            checkpoint("Classifying a sample through the standalone candidate")
    current.update(status="measured", finished_at=now())
    checkpoint("Saved all streaming and schema measurements", True)


if __name__ == "__main__":
    main()
