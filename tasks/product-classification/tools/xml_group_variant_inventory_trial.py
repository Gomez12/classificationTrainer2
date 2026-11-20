"""Measure where the sealed XML group-variant ranking changes supplier candidates."""

import argparse
from collections import Counter
from contextlib import closing
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from importlib import import_module
from itertools import islice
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
from normalized_source_cache import stream_cache
from sample_variant_eligibility import verified_source
from xml_context_inventory_trial import prior_parser


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    spec = read_json(args.spec)
    folder, number = args.spec.parent, spec["round"]
    session = read_json(folder / "progress.json")
    report = TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html"
    wall = datetime.fromisoformat(spec["wall_deadline"]) - timedelta(seconds=20)
    result = {"round": number, "hypothesis": spec["hypothesis"], "status": "running", "started_at": now(),
              "device": "cpu", "metrics": {}, "group_variant_profile": {}}
    last = 0.0

    def available():
        return monotonic() < args.deadline - 20 and datetime.now(timezone.utc) < wall

    def publish(phase, force=False):
        nonlocal last
        if not force and monotonic() - last < 10:
            return
        last = monotonic()
        result.update(phase=phase, updated_at=now(),
                      peak_process_rss_bytes=getrusage(RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024))
        write_json(folder / f"result-{number:02}.json", result)
        page(report, session, result)

    publish("Verifying sealed XML packages and the normalized archive inventory", True)
    bundle = ROOT / ".artifacts/releases/product-classification" / identifier(spec["bundle"])
    manifest = verify(bundle)
    if digest(bundle / "manifest.json") != spec["reference"]["manifest_sha256"]:
        raise ValueError("The evaluated group-variant package changed")
    inventory = (TASK / spec["cache"]["path"]).resolve()
    if not inventory.is_relative_to(TASK.resolve()) or digest(inventory) != spec["cache"]["sha256"]:
        raise ValueError("The source inventory changed")
    caches = read_json(inventory)["artifacts"]
    name = "xml_group_variant_inventory_runtime"
    reader(bundle, name)
    modes = [import_module(f"{name}.{key}") for key in
             ("supplier_archive", "supplier_adapters", "legacy_supplier", "tabular_supplier")]
    product_type = import_module(f"{name}.ingest").Product
    catalog_type = import_module(f"{name}.catalog").Catalog
    search_type = import_module(f"{name}.retrieval").ProductSearch
    original_type = import_module(f"{name}.xml_context_search").XMLContextSearch
    variant = import_module(f"{name}.xml_group_variant_search")
    catalog = catalog_type(bundle / manifest["catalog"]["path"])
    lexical = search_type(catalog)
    original = original_type(lexical, "xml_rank_article_fields")
    challenger = variant.XMLGroupVariantSearch(catalog, lexical)
    limit = read_json(bundle / manifest["runtime"]["policy"])["hybrid_limit"]
    for source in spec["sources"]:
        if not available():
            break
        raw, profile = verified_source(session, source)
        prefix = []
        if cache := caches.get(source):
            parent = cache["parser_manifest_sha256"]
            baseline_reader = prior_parser(parent, bundle)
            with closing(source_records(raw, profile["format"], modes)) as source_prefix:
                prefix = list(islice(source_prefix, spec["prefix_records"]))
            products = stream_cache(cache, source, profile["sha256"], parent, product_type)
        else:
            baseline_reader = manifest["release_id"]
            products = source_records(raw, profile["format"], modes)
        counts = Counter(articles=0, eligible_shape=0, logistics_only=0, changed_rankings=0, changed_lead=0)
        changed_groups = set()
        stats = result["group_variant_profile"][source] = {"complete": False, "cache_release": baseline_reader,
                                                          "counts": counts, "source_sha256": profile["sha256"]}
        proof = []
        with closing(products) as stream:
            for group, product in stream:
                if not available():
                    break
                offset = counts["articles"]
                if offset < len(prefix):
                    old_group, old_product = prefix[offset]
                    if (group, asdict(product)) != (old_group, asdict(old_product)):
                        raise ValueError("The sealed parser changed a normalized source record")
                counts["articles"] += 1
                if counts["articles"] % 10000 == 0:
                    publish(f"Checking actual group variant scope · {source} · {counts['articles']:,}")
                if "Specification " not in product.evidence or not variant.has_distinct_xml_article(product):
                    continue
                if not (article_fields := variant.fields(product.evidence)):
                    continue
                counts["eligible_shape"] += 1
                language = product.language.split("-", 1)[0]
                if not variant.administrative_article(article_fields[1], language):
                    continue
                counts["logistics_only"] += 1
                old = original.retrieve_product(product, limit)
                new = challenger.retrieve_product(product, limit)
                if old != new:
                    counts["changed_rankings"] += 1
                    counts["changed_lead"] += bool(old and new and old[0][0] != new[0][0])
                    if group not in changed_groups and len(proof) < 24:
                        proof.append({"group_sha256": sha256(group.encode()).hexdigest(),
                                      "normalized": asdict(product), "stratum": "group_variant_rank_changed"})
                    changed_groups.add(group)
        stats.update(complete=counts["articles"] == profile["articles"],
                     checked_prefix=min(counts["articles"], len(prefix)), affected_groups=len(changed_groups))
        if proof:
            location = folder / f"group-variant-source-{number:02}-{len(result['group_variant_profile'])}.json"
            write_json(location, {"source": source, "source_sha256": profile["sha256"], "articles": proof})
            stats["private_sample"] = {"path": location.relative_to(ROOT).as_posix(), "sha256": digest(location)}
        publish(f"Saved archive group variant measurement · {source}", True)
    complete = len(result["group_variant_profile"]) == len(spec["sources"]) and all(
        stats["complete"] for stats in result["group_variant_profile"].values())
    result.update(status="measured" if complete else "partial", finished_at=now())
    publish("Saved group variant applicability measurements", True)


if __name__ == "__main__":
    main()
