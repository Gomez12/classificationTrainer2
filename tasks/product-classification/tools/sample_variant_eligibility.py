"""Draw a masked native sample around corroborated variant applicability."""

import argparse
from collections import Counter, defaultdict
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
from cross_source_sample_trial import exclusions, source_records
from declared_variant import DeclaredVariant, normalized_fields
from framework.experiments.runner import now
from framework.methodology.state import ROOT, digest, identifier, read_json, write_json
from framework.release_management.releases import verify
from long_trial import TASK, page
from normalized_source_cache import stream_cache
from product_names import named_fields
from structured_cutting_tool import StructuredCuttingTool, cutting_tool_title
from structured_standard import DRIVE_FIELDS, HEAD_FIELDS, MATERIAL_FIELDS, NORM_FIELDS, StructuredStandard, field_key
from structured_tool_drive import StructuredToolDrive, looks_like_drive_tool
from typed_machine_tap import TypedMachineTap


TAP_FAMILY = re.compile(r"\b(?:machinetap\w*|boortap\w*|handtap\w*|machine[- ]taps?|"
                        r"hand[- ]taps?|combi[- ]taps?|tap (?:set|holder)|gewindebohrer\w*|"
                        r"tarauds?)\b", re.I)


def choose_examples(buckets, quota):
    by_label = defaultdict(list)
    for group, (priority, product, leaf) in buckets.items():
        by_label[leaf].append((priority, group, product))
    candidates = [(number, *row) for records in by_label.values()
                  for number, row in enumerate(sorted(records, key=lambda item: item[:2])[:quota])]
    return sorted(candidates, key=lambda item: item[:3])[:quota]


def variant_fields_present(evidence):
    titles, descriptions, properties = normalized_fields(evidence)
    return len(titles) == 1 and descriptions and properties


def standard_fields_present(evidence):
    keys = {field_key(part.partition(": ")[0]) for part in evidence.split(" | ")}
    return bool(keys & NORM_FIELDS and keys & (MATERIAL_FIELDS | DRIVE_FIELDS | HEAD_FIELDS))


def tap_title_present(evidence):
    titles, descriptions = named_fields(evidence)
    return any(TAP_FAMILY.search(value) for value in titles | descriptions)


SAMPLERS = {
    "declared_variant": (DeclaredVariant, variant_fields_present),
    "structured_standard": (StructuredStandard, standard_fields_present),
    "typed_machine_tap": (TypedMachineTap, tap_title_present),
    "structured_tool_drive": (StructuredToolDrive, looks_like_drive_tool),
    "structured_cutting_tool": (StructuredCuttingTool, cutting_tool_title),
}


def verified_source(session, name):
    if Path(name).name != name:
        raise ValueError("Invalid supplier path")
    path = TASK / "input/DirtyInputData" / name
    known = session["source_profile"][name]
    if digest(path) != known["sha256"]:
        raise ValueError("Supplier input changed after preparation")
    return path, known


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
    wall = datetime.fromisoformat(spec["wall_deadline"]) - timedelta(seconds=20)
    outcome = {"round": number, "hypothesis": spec["hypothesis"], "status": "running", "started_at": now(),
               "metrics": {}, "device": "cpu", "variant_sampling": {}, "private_source_snapshots": {}}
    last = 0.0

    def available():
        return monotonic() < args.deadline - 20 and datetime.now(timezone.utc) < wall

    def publish(phase, force=False):
        nonlocal last
        if not force and monotonic() - last < 10:
            return
        last = monotonic()
        rss = getrusage(RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
        outcome.update(phase=phase, updated_at=now(), peak_process_rss_bytes=rss)
        write_json(folder / f"result-{number:02}.json", outcome)
        page(report, session, outcome)

    publish("Verifying the candidate evidence and excluding reviewed article groups", True)
    bundle = ROOT / ".artifacts/releases/product-classification" / identifier(spec["bundle"])
    manifest = verify(bundle)
    package = "variant_sampling_runtime"
    reader(bundle, package)
    modules = [import_module(f"{package}.{name}") for name in
               ("supplier_archive", "supplier_adapters", "legacy_supplier", "tabular_supplier")]
    product_type = import_module(f"{package}.ingest").Product
    parser_fingerprint = digest(bundle / "manifest.json")

    def normalized_records(path, known):
        descriptor = spec.get("normalized_caches", {}).get(path.name)
        if descriptor is not None:
            return stream_cache(descriptor, path.name, known["sha256"], parser_fingerprint, product_type)
        return source_records(path, known["format"], modules)

    catalog = import_module(f"{package}.catalog").Catalog(bundle / manifest["catalog"]["path"])
    resolver_name = spec.get("resolver", "declared_variant")
    factory, relevant = SAMPLERS[resolver_name]
    eligible = factory(catalog)
    history, prior_ids, _ = exclusions(spec)
    prior_groups = set().union(*(groups for groups, _ in history.values()))
    counterpart_ids, counterpart_groups = set(), set()
    if counterpart := spec.get("exclude_translations_of"):
        source, known = verified_source(session, counterpart)
        count, groups = 0, set()
        with closing(normalized_records(source, known)) as records:
            for group, product in records:
                if not available():
                    break
                count += 1
                groups.add(sha256(group.encode()).hexdigest())
                if product.product_id:
                    counterpart_ids.add(product.product_id)
                if count % 5000 == 0:
                    outcome["counterpart_exclusions"] = {"articles": count, "groups": len(groups)}
                    publish(f"Checking potential translation counterparts · {count:,} articles")
        outcome["counterpart_exclusions"] = {"articles": count, "groups": len(groups)}
        if (count, len(groups)) != (known["articles"], known["groups"]):
            outcome.update(status="partial", finished_at=now())
            publish("Counterpart exclusion scan incomplete", True)
            return
        counterpart_groups = groups
    inspected = {}
    if exposed := spec.get("exclude_representatives"):
        path = (ROOT / exposed["path"]).resolve()
        if not path.is_relative_to(folder.resolve()) or digest(path) != exposed["sha256"]:
            raise ValueError("Previously inspected scope examples differ from their fingerprint")
        inspected = read_json(path)

    for index, source in enumerate(spec["sources"], 1):
        if not available():
            break
        path, known = verified_source(session, source)
        excluded = prior_groups | (counterpart_groups if source != counterpart else set())
        visited, applicable_groups = set(), set()
        prior_locators = history.get(source, (set(), set()))[1] | {
            item["location"] for item in inspected.get(source, {}).values()}
        matches, controls = {}, {}
        counts = Counter()
        stats = {"counts": counts, "complete": False, "format": known["format"],
                 "backend": "verified_cache" if source in spec.get("normalized_caches", {}) else "sealed_parser"}
        outcome["variant_sampling"][source] = stats
        seed = f"{spec['sample_seed']}:{source}".encode()
        with closing(normalized_records(path, known)) as records:
            for group_id, product in records:
                if not available():
                    break
                group = sha256(group_id.encode()).hexdigest()
                visited.add(group)
                counts["articles"] += 1
                if (product.location in prior_locators or (source != counterpart and product.product_id in counterpart_ids)
                        or (product.supplier_id, product.product_id) in prior_ids):
                    excluded.add(group)
                if not product.reason and product.product_id and relevant(product.evidence):
                    leaf = eligible.choose(product)
                    counts["applicable_articles"] += leaf is not None
                    if leaf is not None:
                        applicable_groups.add(group)
                    if group in excluded:
                        continue
                    bucket = matches if leaf else controls
                    priority = sha256(seed + product.location.encode()).hexdigest()
                    if group not in bucket or priority < bucket[group][0]:
                        bucket[group] = (priority, product, leaf)
                if counts["articles"] % 3000 == 0:
                    publish(f"Drawing masked variant cases · {source} · {counts['articles']:,} articles")
        counts.update(groups=len(visited), excluded_known_groups=len(excluded & visited))
        counts["applicable_groups"] = len(applicable_groups)
        for group in excluded:
            matches.pop(group, None)
            controls.pop(group, None)
        for group in matches:
            controls.pop(group, None)
        stats["complete"] = (counts["articles"], counts["groups"]) == (known["articles"], known["groups"])
        counts["eligible_match_groups"] = len(matches)
        counts["near_control_groups"] = len(controls)
        counts["distinct_matching_catalog_leaves"] = len({record[2] for record in matches.values()})
        draw = []
        for category, bucket in (("eligible", matches), ("near_control", controls)):
            selection = choose_examples(bucket, spec["quotas"][category])
            counts[f"selected_{category}"] = len(selection)
            draw.extend({"stratum": category, "group_sha256": group, "normalized": asdict(product)}
                        for _, _, group, product in selection)
        if stats["complete"]:
            destination = folder / f"variant-native-{number:02}-{index:02}.json"
            write_json(destination, {"source": source, "source_sha256": known["sha256"], "source_counts": counts,
                "normalized_with_release": manifest["release_id"], "manifest_sha256": digest(bundle / "manifest.json"),
                "selection": {"seed": spec["sample_seed"], "quotas": spec["quotas"], "prior_reviews": spec["prior_reviews"],
                              "exclude_translations_of": counterpart,
                              "candidate_codes_masked": True, "resolver": resolver_name, "complete": True}, "articles": draw})
            outcome["private_source_snapshots"][source] = {"path": destination.relative_to(ROOT).as_posix(),
                                                            "sha256": digest(destination)}
        publish(f"Saved {len(draw)} masked samples · {source}", True)
    complete = (list(outcome["variant_sampling"]) == spec["sources"]
                and all(row["complete"] for row in outcome["variant_sampling"].values()))
    outcome.update(status="measured" if complete else "partial", finished_at=now())
    publish("Saved independent native variant candidates and near controls", True)


if __name__ == "__main__":
    main()
