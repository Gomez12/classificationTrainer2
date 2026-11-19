"""Draw a stratified, private article-group sample from the French supplier archive."""

import argparse
from contextlib import closing
from dataclasses import asdict, replace
from hashlib import sha256
from heapq import heappush, heapreplace
from importlib import import_module
from itertools import groupby
from pathlib import Path
from random import Random
from time import monotonic

from archive_trial import reader
from framework.experiments.runner import now
from framework.methodology.state import ROOT, digest, identifier, read_json, write_json
from framework.release_management.releases import verify
from long_trial import TASK, page


def stream(module, adapters, path):
    with module.webshop_member(path) as payload:
        if not payload or not payload[1]:
            raise ValueError("Expected a supported ZIP with a declared product language")
        member, language = payload
        with closing(adapters.xml_records(member, lambda _: None)) as articles:
            for article in articles:
                yield article.group, replace(article.product, language=language)


def run(spec, folder, deadline):
    started = monotonic()
    number = spec["round"]
    progress = read_json(folder / "progress.json")
    report = TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html"
    receipt = read_json(TASK / "experiments/sessions" / f"{spec['session']}-start.json")
    current = {"round": number, "hypothesis": spec["hypothesis"], "status": "running",
               "started_at": now(), "metrics": {}, "source_sampling": {}}
    last_update = 0.0

    def checkpoint(phase, force=False):
        nonlocal last_update
        if not force and monotonic() - last_update < 10:
            return
        last_update = monotonic()
        current.update(phase=phase, updated_at=now())
        write_json(folder / f"result-{number:02}.json", current)
        page(report, progress, current)

    def source(key):
        name = spec[key]
        if Path(name).name != name:
            raise ValueError("Invalid supplier source name")
        path = TASK / "input/DirtyInputData" / name
        if digest(path) != receipt["input_fingerprints"][f"DirtyInputData/{name}"]:
            raise ValueError("A sampling input changed during the session")
        return path

    checkpoint("Verifying the supplier reader and both source archives", True)
    source_path = source("source")
    overlaps_path = source("exclude_translations_of")
    bundle = ROOT / ".artifacts/releases/product-classification" / identifier(spec["bundle"])
    verify(bundle)
    reader(bundle, "archive_group_runtime")
    archives = import_module("archive_group_runtime.supplier_archive")
    adapters = import_module("archive_group_runtime.supplier_adapters")
    other_groups, other_articles = set(), set()
    with closing(stream(archives, adapters, overlaps_path)) as products:
        for group, product in products:
            other_groups.add(group)
            other_articles.add(product.product_id)
            if monotonic() > deadline - 20:
                raise TimeoutError("Timed out while building the translation exclusion identities")
    sample = current["source_sampling"]
    sample.update(articles=0, groups=0, eligible_groups=0, usable_sample=0, overlapping_groups=0,
                  excluded_translation_groups=len(other_groups), excluded_translation_articles=len(other_articles))
    expected = receipt["source_profile"][source_path.name]
    previous_groups, previous_products = set(), set()
    if previous := spec.get("exclude_previous_sample"):
        relative = Path(previous["path"])
        path = (ROOT / relative).resolve()
        if relative.is_absolute() or not path.is_relative_to(ROOT / ".artifacts") or digest(path) != previous["sha256"]:
            raise ValueError("Prior review snapshot differs from its registered artifact")
        saved = read_json(path)
        if saved["source"] != source_path.name or saved["source_sha256"] != expected["sha256"]:
            raise ValueError("Prior review snapshot belongs to another source version")
        previous_groups = {row["group_sha256"] for row in saved["articles"]}
        previous_products = {(row["normalized"]["supplier_id"], row["normalized"]["product_id"])
                             for row in saved["articles"]}
        sample["earlier_review_groups"] = 0
    strata = spec["strata"]
    quota = spec["groups_per_stratum"]
    buckets = [[] for _ in range(strata)]
    visited = set()
    rng = Random(spec["sample_seed"])
    with closing(stream(archives, adapters, source_path)) as products:
        for group, members in groupby(products, key=lambda entry: entry[0]):
            if monotonic() >= deadline - 20:
                break
            if group in visited:
                raise ValueError("A source group is non-contiguous")
            visited.add(group)
            bucket = buckets[min(strata - 1, sample["groups"] * strata // expected["groups"])]
            sample["groups"] += 1
            overlap = group in other_groups
            group_hash = sha256(group.encode()).hexdigest()
            earlier = group_hash in previous_groups
            selected, eligible = None, 0
            for _, product in members:
                sample["articles"] += 1
                if product.product_id in other_articles:
                    overlap = True
                if (product.supplier_id, product.product_id) in previous_products:
                    earlier = True
                if not overlap and not earlier and product.evidence and product.product_id and not product.reason:
                    eligible += 1
                    if rng.randrange(eligible) == 0:
                        selected = product
            if overlap:
                sample["overlapping_groups"] += 1
            if earlier:
                sample["earlier_review_groups"] += 1
            if not overlap and not earlier and selected is not None:
                sample["eligible_groups"] += 1
                rank = rng.getrandbits(63)
                entry = (rank, sample["groups"], group_hash, selected)
                if len(bucket) < quota:
                    heappush(bucket, entry)
                    sample["usable_sample"] += 1
                elif rank > bucket[0][0]:
                    heapreplace(bucket, entry)
            if sample["groups"] % 250 == 0:
                checkpoint(f"Drawing supplier groups · {sample['groups']:,}/{expected['groups']:,} traversed")
    complete = sample["groups"] == expected["groups"] and sample["articles"] == expected["articles"]
    sample["strata_sizes"] = [len(bucket) for bucket in buckets]
    current.update(status="measured" if complete and all(len(bucket) == quota for bucket in buckets) else "partial",
                   finished_at=now(), source_sampling_seconds=monotonic() - started)
    snapshot = folder / f"supplier-snapshot-{number:02}.json"
    write_json(snapshot, {
        "source": source_path.name, "source_sha256": expected["sha256"], "source_counts": sample,
        "normalized_with_release": spec["bundle"], "manifest_sha256": digest(bundle / "manifest.json"),
        "selection": {"seed": spec["sample_seed"], "strata": strata, "quota_per_stratum": quota,
                      "exclude_previous_sample": spec.get("exclude_previous_sample")},
        "articles": [{"stratum": stratum, "group_sha256": group, "normalized": asdict(product)}
                     for stratum, bucket in enumerate(buckets, 1)
                     for _, _, group, product in sorted(bucket, key=lambda entry: entry[1])],
    })
    current["private_supplier_snapshot"] = {"path": snapshot.relative_to(ROOT).as_posix(), "sha256": digest(snapshot)}
    checkpoint("Saved the provisional review sample with original article locators", True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True, type=Path)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--deadline", required=True, type=float)
    args = parser.parse_args()
    run(read_json(args.spec), args.spec.parent, args.deadline)


if __name__ == "__main__":
    main()
