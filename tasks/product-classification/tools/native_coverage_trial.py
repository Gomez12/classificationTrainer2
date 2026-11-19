"""Measure standalone classification coverage on complete, pinned native exports."""

import argparse
from collections import Counter
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from statistics import median
import sys
from time import monotonic

from long_trial import ROOT, TASK, page, select_standalone
from title_trial import predicted
from framework.experiments.runner import now
from framework.methodology.state import digest, read_json, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    spec = read_json(args.spec)
    folder = args.spec.parent
    number = spec["round"]
    progress = read_json(folder / "progress.json")
    report = TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html"
    wall_deadline = datetime.fromisoformat(spec["wall_deadline"])
    source_snapshot = read_json(TASK / "experiments/sessions" / f"{spec['session']}-start.json")["input_fingerprints"]
    output_path = folder / f"native-coverage-{number:02}.jsonl"
    current = {
        "round": number, "hypothesis": spec["hypothesis"], "status": "running",
        "started_at": now(), "metrics": {}, "native_coverage": {},
    }
    latencies = []
    model_calls = 0
    last_update = 0.0

    def available():
        return (monotonic() < args.deadline - 16
                and datetime.now(timezone.utc) < wall_deadline - timedelta(seconds=16))

    def publish(phase, force=False):
        nonlocal last_update
        if not force and monotonic() - last_update < 8:
            return
        last_update = monotonic()
        current.update(
            phase=phase, updated_at=now(),
            model_invocations=model_calls,
            median_latency_seconds=median(latencies) if latencies else None,
            peak_process_rss_bytes=getrusage(RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024),
        )
        write_json(folder / f"result-{number:02}.json", current)
        page(report, progress, current)

    publish("Verifying the independently installed classifier", True)
    classifier, reader, bundle = select_standalone(args.model_dir, spec["standalone_release"])
    current["standalone_bundle"] = bundle
    classifier.warm()
    current["device"] = classifier.model.device
    with output_path.open("x", encoding="utf-8") as output:
        for name, expected in spec["coverage_sources"].items():
            if Path(name).name != name:
                raise ValueError("Invalid source filename")
            file = TASK / "input/DirtyInputData" / name
            checksum = digest(file)
            if checksum != source_snapshot[f"DirtyInputData/{name}"]:
                raise ValueError("The native coverage input differs from the session snapshot")
            counts = Counter()
            reasons = Counter()
            record = {"expected": expected, "processed": 0, "identified": 0, "statuses": {}, "complete": False,
                      "source_sha256": checksum}
            current["native_coverage"][name] = record
            started = monotonic()
            articles = reader(file, file.suffix.lower())
            while available():
                article = next(articles, None)
                if article is None:
                    record["complete"] = record["processed"] == expected
                    if not record["complete"]:
                        raise ValueError("Native source article count differs from its validated snapshot")
                    break
                result, details = classifier.classify(article)
                status, leaf = predicted(result)
                entry = result["Classification"][0]
                if (result["ProductId"] != article.product_id or result["SupplierId"] != article.supplier_id
                        or result["Source"]["Locator"] != article.location
                        or result["ReleaseVersion"] != bundle["release_id"]):
                    raise ValueError("Classification altered source or release identity")
                if leaf and entry["EzBaseClassification"] != classifier.catalog.result(
                    leaf, entry["EzBaseClassification"]["DescriptionLanguage"]
                ):
                    raise ValueError("Classification disagrees with the sealed catalog")
                output.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
                counts[status] += 1
                if entry["Reason"]:
                    reasons[entry["Reason"]["Code"]] += 1
                record["identified"] += article.product_id is not None
                latencies.append(details["seconds"])
                model_calls += details.get("model_seconds") is not None
                record.update(processed=sum(counts.values()), statuses=dict(counts), reasons=dict(reasons),
                              seconds=monotonic() - started)
                publish(f"Classifying {name} · {record['processed']}/{expected}")
            output.flush()
            publish(f"Saved classification records for {name}", True)
    result_complete = all(record["complete"] for record in current["native_coverage"].values())
    current.update(
        status="measured" if result_complete else "partial", finished_at=now(),
        output_artifact={"path": output_path.relative_to(ROOT).as_posix(), "sha256": digest(output_path)},
    )
    publish("Saved standalone classification coverage", True)


if __name__ == "__main__":
    main()
