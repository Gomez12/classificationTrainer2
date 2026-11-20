"""Resolve a frozen source draw into sealed-runtime evidence for independent review."""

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

from archive_group_trial import stream
from archive_trial import reader
from framework.experiments.runner import now
from framework.methodology.state import ROOT, digest, identifier, read_json, write_json
from framework.release_management.releases import verify
from long_trial import TASK, page
from stratified_supplier_trial import source_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    spec = read_json(args.spec)
    number = spec["round"]
    folder = args.spec.parent
    progress = read_json(folder / "progress.json")
    receipt = read_json(TASK / "experiments/sessions" / f"{spec['session']}-start.json")
    report = TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html"
    wall = datetime.fromisoformat(spec["wall_deadline"]) - timedelta(seconds=20)
    counts, rejected = Counter(), Counter()
    result = {"round": number, "hypothesis": spec["hypothesis"], "status": "running", "started_at": now(),
              "updated_at": now(), "device": "cpu", "metrics": {},
              "source_materialization": {"counts": counts, "rejected": rejected}}
    last = 0.0

    def available():
        return monotonic() < args.deadline - 20 and datetime.now(timezone.utc) < wall

    def publish(phase, force=False):
        nonlocal last
        if not force and monotonic() - last < 10:
            return
        last = monotonic()
        memory = getrusage(RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
        result.update(phase=phase, updated_at=now(), peak_process_rss_bytes=memory)
        write_json(folder / f"result-{number:02}.json", result)
        page(report, progress, result)

    publish("Verifying the frozen sampling draw and sealed normalization runtime", True)
    descriptor = spec["draw"]
    selection_path = (ROOT / descriptor["path"]).resolve()
    if not selection_path.is_relative_to(folder.resolve()) or digest(selection_path) != descriptor["sha256"]:
        raise ValueError("The sampling draw fingerprint has changed")
    selection = read_json(selection_path)
    source = selection["source"]
    if selection["source_sha256"] != receipt["source_profile"][source]["sha256"]:
        raise ValueError("The selection belongs to another source version")
    chosen = {row["location"]: row for row in selection["articles"]}
    if len(chosen) != len(selection["articles"]) or len({row["group_sha256"] for row in chosen.values()}) != len(chosen):
        raise ValueError("The draw contains repeated source locators or groups")
    source_archive = source_path(receipt, source)
    counterpart = source_path(receipt, spec["exclude_translations_of"])
    bundle = ROOT / ".artifacts/releases/product-classification" / identifier(spec["bundle"])
    manifest = verify(bundle)
    package = "stratified_materialization_runtime"
    reader(bundle, package)
    archives = import_module(f"{package}.supplier_archive")
    adapters = import_module(f"{package}.supplier_adapters")

    translated = set()
    with closing(stream(archives, adapters, counterpart)) as products:
        for _, product in products:
            if not available():
                break
            counts["translation_articles_read"] += 1
            if product.product_id:
                translated.add(product.product_id)
            if counts["translation_articles_read"] % 2000 == 0:
                publish(f"Registering possible translation identifiers · {counts['translation_articles_read']:,}")
    if counts["translation_articles_read"] != receipt["source_profile"][counterpart.name]["articles"]:
        result.update(status="partial", finished_at=now())
        publish("Counterpart identity exclusions are incomplete", True)
        return

    matched = {}
    products_seen = set()
    with closing(stream(archives, adapters, source_archive)) as products:
        for group, product in products:
            if not available():
                break
            counts["source_articles_read"] += 1
            if scope := chosen.get(product.location):
                counts["matched_locators"] += 1
                if sha256(group.encode()).hexdigest() != scope["group_sha256"]:
                    raise ValueError("The current reader disagrees with the selected article group")
                identity = (product.supplier_id, product.product_id)
                if product.product_id in translated:
                    rejected["possible_translation"] += 1
                elif identity in products_seen:
                    rejected["duplicate_product_identity"] += 1
                elif product.reason or not product.evidence or not product.product_id:
                    rejected["unusable_record"] += 1
                else:
                    entry = {"stratum": scope["stratum"], "group_sha256": scope["group_sha256"],
                             "normalized": asdict(product)}
                    matched[product.location] = entry
                    products_seen.add(identity)
                    counts["selected_records"] += 1
            if counts["source_articles_read"] % 15000 == 0:
                publish(f"Resolving selected groups · {counts['source_articles_read']:,} source articles read")
    complete = (len(chosen) == counts["matched_locators"]
                and counts["source_articles_read"] == selection["source_counts"]["articles"])
    if complete:
        destination = folder / f"supplier-snapshot-{number:02}.json"
        write_json(destination, {
            "source": source, "source_sha256": selection["source_sha256"], "source_counts": selection["source_counts"],
            "normalized_with_release": manifest["release_id"], "manifest_sha256": digest(bundle / "manifest.json"),
            "selection": {"draw": descriptor, "complete": True, "excluded": dict(rejected)},
            "articles": [matched[name] for name in chosen if name in matched],
        })
        result["private_supplier_snapshot"] = {"path": destination.relative_to(ROOT).as_posix(),
                                                 "sha256": digest(destination)}
    result.update(status="measured" if complete else "partial", finished_at=now())
    publish("Saved verified native evidence for Teacher review" if complete else "Native reading incomplete", True)


if __name__ == "__main__":
    main()
