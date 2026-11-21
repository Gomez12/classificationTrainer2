"""Measure and draw masked certified-hardware groups from a sealed source."""

import argparse
from collections import Counter
from contextlib import closing
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from importlib import import_module
from pathlib import Path
import re
from resource import RUSAGE_SELF, getrusage
import sys
from time import monotonic

from archive_trial import reader
from certified_hardware import CertifiedHardware, ratings, source_fields
from cross_source_sample_trial import exclusions
from framework.experiments.runner import now
from framework.methodology.state import digest, identifier, read_json, write_json
from framework.release_management.releases import verify
from long_trial import ROOT, TASK, page
from normalized_source_cache import stream_cache
from product_names import DESCRIPTION_FIELDS, TITLE_FIELDS, normalized_name
from stratified_supplier_trial import source_path


CYLINDER = re.compile(r"\b(?:euro[- ]?)?profielcilinders?\b", re.IGNORECASE)
HINGE = re.compile(r"\b(?:kogellagerscharnier\w*|veiligheidsscharnier\w*)\b", re.IGNORECASE)


def article_role(evidence):
    if not (CYLINDER.search(evidence) or HINGE.search(evidence)):
        return None
    parts = []
    for item in evidence.split(" | "):
        name, separator, value = item.partition(": ")
        if separator and name.strip().casefold() in TITLE_FIELDS | DESCRIPTION_FIELDS:
            parts.append(value[:170])
    named = " ".join(parts)
    matching = [role for role, pattern in (("cylinder", CYLINDER), ("hinge", HINGE)) if pattern.search(named)]
    return matching[0] if len(matching) == 1 else None


def article_brands(evidence):
    fields = source_fields(evidence)
    return {value for name in ("brand", "merk", "manufacturer", "fabrikant") for value in fields.get(name, ()) if value}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    spec = read_json(args.spec)
    folder, number = args.spec.parent, spec["round"]
    progress = read_json(folder / "progress.json")
    preparation = read_json(TASK / "experiments/sessions" / f"{spec['session']}-start.json")
    report = TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html"
    wall = datetime.fromisoformat(spec["wall_deadline"]) - timedelta(seconds=15)
    counts = Counter()
    current = {"round": number, "hypothesis": spec["hypothesis"], "status": "running", "started_at": now(),
               "device": "cpu", "metrics": {}, "certified_hardware_source": counts}
    last = 0.0

    def available():
        return monotonic() < args.deadline - 15 and datetime.now(timezone.utc) < wall

    def publish(phase, force=False):
        nonlocal last
        if not force and monotonic() - last < 10:
            return
        last = monotonic()
        scale = 1 if sys.platform == "darwin" else 1024
        current.update(phase=phase, updated_at=now(), peak_process_rss_bytes=getrusage(RUSAGE_SELF).ru_maxrss * scale)
        write_json(folder / f"result-{number:02}.json", current)
        page(report, progress, current)

    publish("Checking the sealed parser, source identity and separate supplier groups", True)
    source = source_path(preparation, spec["source"])
    known = preparation["source_profile"][source.name]
    bundle = ROOT / ".artifacts/releases/product-classification" / identifier(spec["bundle"])
    manifest = verify(bundle)
    checksum = digest(bundle / "manifest.json")
    if checksum != spec["reference"]["manifest_sha256"]:
        raise ValueError("The sealed source parser changed")
    package = "certified_hardware_sample_runtime"
    reader(bundle, package)
    ingest = import_module(f"{package}.ingest")
    table = import_module(f"{package}.tabular_supplier")
    catalog_type = import_module(f"{package}.catalog").Catalog
    catalog = catalog_type(bundle / manifest["catalog"]["path"])
    guard = CertifiedHardware(catalog)
    history, identities, _ = exclusions(spec)
    blocked = set().union(*(groups for groups, _ in history.values()))
    old_locations = history.get(source.name, (set(), set()))[1]
    counterparts = set()
    for name, descriptor in spec["counterpart_caches"].items():
        source_checksum = preparation["source_profile"][name]["sha256"]
        with closing(stream_cache(descriptor, name, source_checksum,
                                  descriptor["parser_manifest_sha256"], ingest.Product)) as archive:
            group_keys = {group for group, _ in archive if available()}
        if len(group_keys) != descriptor["groups"] or not available():
            raise TimeoutError("A counterpart cache did not reproduce its prepared inventory")
        counterparts.update(group_keys)

    groups, qualifying_groups, samples = set(), set(), {}
    other_brands = {normalized_name(brand) for brand in spec.get("excluded_development_brands", ())}
    seed = str(spec["sample_seed"]).encode()
    with closing(table.archived_tabular_records(source)) as stream:
        for record in stream:
            if not available():
                break
            counts["articles"] += 1
            product = record.product
            if counts["articles"] % 15000 == 0:
                publish(f"Scanning table article evidence · {counts['articles']:,}/{known['articles']:,}")
            if product.reason or not product.product_id or not (role := article_role(product.evidence)):
                continue
            counts["in_named_scope"] += 1
            groups.add(record.group)
            nominated = guard.choose(product)
            if nominated:
                qualifying_groups.add(record.group)
                counts["qualifier_matched_articles"] += 1
                labels = catalog.labels(nominated, "nl-NL")
                rating, = ratings(" ".join(label or "" for label in labels))
                stratum = f"{role}_{rating}"
            else:
                stratum = f"{role}_nearby"
            counts[stratum] += 1
            if other_brands:
                brands = article_brands(product.evidence)
                if not brands or brands & other_brands:
                    counts["excluded_unknown_or_development_brand"] += 1
                    continue
            group_hash = sha256(record.group.encode()).hexdigest()
            if (group_hash in blocked or product.location in old_locations or record.group in counterparts
                    or (product.supplier_id, product.product_id) in identities):
                continue
            rank = sha256(seed + bytes.fromhex(group_hash) + product.location.encode()).digest()
            if group_hash not in samples or samples[group_hash][0] > rank:
                samples[group_hash] = (rank, stratum, product)

    counts["named_scope_groups"] = len(groups)
    counts["qualifier_matched_groups"] = len(qualifying_groups)
    counts["eligible_unseen_groups"] = len(samples)
    complete = counts["articles"] == known["articles"]
    if complete:
        selected = []
        selected_by_stratum = {}
        for name, quota in spec["quotas"].items():
            options = sorted((rank, group, product) for group, (rank, stratum, product) in samples.items()
                             if stratum == name)
            selected_by_stratum[name] = {"selected": min(quota, len(options)), "eligible": len(options), "quota": quota}
            selected.extend({"stratum": name, "group_sha256": group, "normalized": asdict(product)}
                            for _, group, product in options[:quota])
        selected.sort(key=lambda row: int(row["normalized"]["location"].split(":")[-1]))
        if not selected:
            raise ValueError("No previously unseen hardware groups satisfied any quota")
        destination = folder / f"certified-hardware-source-{number:02}.json"
        write_json(destination, {
            "source": source.name, "source_sha256": known["sha256"], "source_counts": dict(counts),
            "normalized_with_release": manifest["release_id"], "manifest_sha256": checksum,
            "selection": {"seed": spec["sample_seed"], "quotas": spec["quotas"], "candidate_codes_masked": True,
                          "method": "Deterministic sampling by declared article role and qualification evidence",
                          "earlier_teacher_reference_manifests": spec["prior_reviews"],
                          **({"excluded_development_brands": sorted(other_brands)} if other_brands else {})},
            "articles": selected,
        })
        current["private_supplier_snapshot"] = {"path": destination.relative_to(ROOT).as_posix(), "sha256": digest(destination)}
        current["selected_hardware_groups"] = selected_by_stratum
    current.update(status="measured" if complete else "partial", finished_at=now())
    publish("Saved masked hardware reference draw for Teacher review" if complete else "Saved partial scope counts", True)


if __name__ == "__main__":
    main()
