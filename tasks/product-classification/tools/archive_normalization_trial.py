"""Measure cold normalization and checked replay of frozen supplier archives."""

import argparse
from collections import Counter
from contextlib import closing
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from importlib import import_module
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
import sys
from time import monotonic

from archive_trial import reader
from cross_source_sample_trial import source_records
from framework.experiments.runner import now
from framework.methodology.state import ROOT, digest, identifier, read_json, write_json
from framework.release_management.releases import verify
from long_trial import TASK, page
from normalized_source_cache import VERSION, draft_cache, encode, stream_cache
from sample_variant_eligibility import SAMPLERS, verified_source


def scan(records, eligible, relevant, confirmations, available, publish, capture=None):
    groups, product_hash = set(), sha256()
    counts = Counter()
    observed = set()
    for group, product in records:
        if not available():
            break
        counts["articles"] += 1
        groups.add(group)
        if capture:
            data = encode(group, product)
            product_hash.update(data)
            capture.write(data)
        if product.location in confirmations:
            row = confirmations[product.location]
            if row["group_sha256"] != sha256(group.encode()).hexdigest() or asdict(product) != row["normalized"]:
                raise ValueError("Normalized article differs from the frozen reviewed source evidence")
            observed.add(product.location)
        if not product.reason and product.product_id and relevant(product.evidence) and eligible.choose(product):
            counts["applicable_articles"] += 1
        if counts["articles"] % 3000 == 0:
            publish(counts)
    counts.update(groups=len(groups), verified_sample_rows=len(observed))
    return dict(counts), product_hash.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    spec = read_json(args.spec)
    folder = args.spec.parent
    number = spec["round"]
    session = read_json(folder / "progress.json")
    report = TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html"
    wall = datetime.fromisoformat(spec["wall_deadline"]) - timedelta(seconds=25)
    result = {"round": number, "hypothesis": spec["hypothesis"], "status": "running", "started_at": now(),
              "metrics": {}, "device": "cpu", "normalized_source_cache": {}}
    last = 0.0

    def available():
        return monotonic() < args.deadline - 25 and datetime.now(timezone.utc) < wall

    def publish(phase, force=False):
        nonlocal last
        if not force and monotonic() < last + 12:
            return
        last = monotonic()
        rss = getrusage(RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
        result.update(phase=phase, updated_at=now(), peak_process_rss_bytes=rss)
        write_json(folder / f"result-{number:02}.json", result)
        page(report, session, result)

    publish("Checking archived input and the sealed article parser", True)
    bundle = ROOT / ".artifacts/releases/product-classification" / identifier(spec["bundle"])
    manifest = verify(bundle)
    parser_sha256 = digest(bundle / "manifest.json")
    package = "source_cache_trial_runtime"
    reader(bundle, package)
    modules = [import_module(f"{package}.{name}") for name in
               ("supplier_archive", "supplier_adapters", "legacy_supplier", "tabular_supplier")]
    catalog = import_module(f"{package}.catalog").Catalog(bundle / manifest["catalog"]["path"])
    product_type = import_module(f"{package}.ingest").Product
    factory, relevant = SAMPLERS[spec["resolver"]]
    eligible = factory(catalog)
    for name in spec["sources"]:
        source, known = verified_source(session, name)
        confirmations = {}
        if evidence := spec.get("review_snapshots", {}).get(name):
            path = (ROOT / evidence["path"]).resolve()
            if not path.is_relative_to(folder.resolve()) or digest(path) != evidence["sha256"]:
                raise ValueError("The independent source evidence changed")
            snapshot = read_json(path)
            if snapshot["source"] != name or snapshot["source_sha256"] != known["sha256"]:
                raise ValueError("The evidence belongs to another source version")
            confirmations = {row["normalized"]["location"]: row for row in snapshot["articles"]}
        stats = result["normalized_source_cache"][name] = {"complete": False}

        def update(stage, counts):
            stats[f"{stage}_progress"] = dict(counts)
            publish(f"{stage.title()} normalized supplier stream · {name} · {counts['articles']:,} articles")

        began = monotonic()
        stream_path = None
        try:
            with draft_cache(known["sha256"], parser_sha256) as (capture, stream_path, destination):
                with closing(source_records(source, known["format"], modules)) as records:
                    cold, payload = scan(records, eligible, relevant, confirmations, available,
                                         lambda counts: update("building", counts), capture)
            stats["cold_seconds"] = monotonic() - began
            stats["cold"] = cold
            if (cold.get("articles", 0), cold.get("groups"), cold.get("verified_sample_rows")) != (
                known["articles"], known["groups"], len(confirmations)
            ):
                break
            descriptor = {"version": VERSION, "path": stream_path.relative_to(ROOT).as_posix(),
                          "source_name": name, "source_sha256": known["sha256"],
                          "parser_manifest_sha256": parser_sha256, "sha256": digest(stream_path),
                          "bytes": stream_path.stat().st_size, "payload_sha256": payload,
                          "articles": cold["articles"], "groups": cold["groups"],
                          "origin": {"session": spec["session"], "round": number}}
            started = monotonic()
            checked = stream_cache(descriptor, name, known["sha256"], parser_sha256, product_type)
            with closing(checked) as records:
                warm, _ = scan(records, eligible, relevant, confirmations, available,
                               lambda counts: update("replaying", counts))
            stats.update(warm=warm, warm_seconds=monotonic() - started, complete=warm == cold)
            if warm != cold:
                break
            destination.hardlink_to(stream_path)
            descriptor["path"] = destination.relative_to(ROOT).as_posix()
            stats["artifact"] = descriptor
            publish(f"Verified cached articles, group counts and resolver applicability · {name}", True)
        finally:
            if stream_path is not None:
                stream_path.unlink(missing_ok=True)
    complete = (list(result["normalized_source_cache"]) == spec["sources"]
                and all(stats["complete"] for stats in result["normalized_source_cache"].values()))
    result.update(status="measured" if complete else "partial", finished_at=now())
    publish("Saved source cache replay and integrity measurements", True)


if __name__ == "__main__":
    main()
