"""Measure exact resolver eligibility across full source streams without model inference."""

import argparse
from collections import Counter
from contextlib import closing
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from importlib import import_module
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
import sys
from time import monotonic

from archive_trial import reader
from build_archive_candidate import ROOT, TASK
from declared_variant import DeclaredVariant, normalized_fields
from framework.experiments.runner import now
from framework.methodology.state import digest, identifier, read_json, write_json
from framework.release_management.releases import verify
from long_trial import page
from role_retrieval import words


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    spec = read_json(args.spec)
    folder = args.spec.parent
    index = spec["round"]
    session = read_json(folder / "progress.json")
    report = TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html"
    sources = session["source_profile"]
    limit = datetime.fromisoformat(spec["wall_deadline"]) - timedelta(seconds=20)
    current = {"round": index, "hypothesis": spec["hypothesis"], "status": "running",
               "started_at": now(), "metrics": {}, "resolver_profile": {}, "device": "cpu"}
    last = 0.0

    def available():
        return monotonic() < args.deadline - 20 and datetime.now(timezone.utc) < limit

    def publish(phase, force=False):
        nonlocal last
        if not force and monotonic() - last < 10:
            return
        last = monotonic()
        current.update(phase=phase, updated_at=now(),
                       peak_process_rss_bytes=getrusage(RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024))
        write_json(folder / f"result-{index:02}.json", current)
        page(report, session, current)

    publish("Verifying the standalone resolver package", True)
    bundle = ROOT / ".artifacts/releases/product-classification" / identifier(spec["bundle"])
    manifest = verify(bundle)
    parse = reader(bundle, "resolver_profile_runtime")
    engine = import_module("resolver_profile_runtime.classifier").Classifier(bundle)
    resolvers = {name: getattr(engine, name, None)
                 for name in ("standard_evidence", "direct_title", "machine_evidence")}
    declared_variant = DeclaredVariant(engine.catalog) if spec.get("profile_declared_variant") else None
    if declared_variant:
        variants = current["declared_variant_profile"] = {}
    representative_matches = {}
    current["standalone_bundle"] = {"release_id": manifest["release_id"], "path": bundle.relative_to(ROOT).as_posix(),
                                    "manifest_sha256": digest(bundle / "manifest.json")}
    for name in spec["sources"]:
        if not available():
            break
        if Path(name).name != name:
            raise ValueError("Invalid supplier file name")
        source = TASK / "input/DirtyInputData" / name
        if digest(source) != sources[name]["sha256"]:
            raise ValueError("The supplier file changed since preparation")
        source_total = sources[name]["articles"]
        target = spec.get("source_limits", {}).get(name, source_total)
        if type(target) is not int or not 1 <= target <= source_total:
            raise ValueError("The requested source profile limit is outside the measured inventory")
        count = current["resolver_profile"][name] = {
            "target": target, "source_articles": source_total,
            "read": 0, "standard_evidence": 0, "machine_evidence": 0, "direct_title": 0,
            "remaining": 0, "errors": 0, "complete": False,
        }
        if declared_variant:
            variant_counts = variants[name] = Counter()
            representative_matches[name] = {}
        known = Counter()
        began = monotonic()
        with closing(parse(source, source.suffix.lower())) as products:
            while available():
                if target < source_total and count["read"] == target:
                    count["complete"] = count["errors"] == 0
                    break
                product = next(products, None)
                if product is None:
                    count["complete"] = count["read"] == count["target"] and count["errors"] == 0
                    break
                count["read"] += 1
                if product.reason or not product.product_id or not product.location:
                    count["errors"] += 1
                else:
                    if declared_variant:
                        titles, descriptions, properties = normalized_fields(product.evidence)
                        variant_counts["typed_variant_fields"] += bool(properties)
                        variant_counts["typed_variant_with_two_role_fields"] += bool(properties and len(titles) == 1 and descriptions)
                        if properties and len(titles) == 1:
                            role = tuple(words(next(iter(titles))))
                            variant_counts["typed_variant_with_unique_catalog_role"] += role in declared_variant.unambiguous_roles
                        if properties and (variant_leaf := declared_variant.choose(product)):
                            if variant_leaf not in engine.catalog.nodes or variant_leaf.count("/") != 3:
                                raise ValueError("A declared variant proposed a path outside the catalog")
                            variant_counts["declared_variant_matches"] += 1
                            examples = representative_matches[name]
                            if len(examples) < 8 and variant_leaf not in examples:
                                examples[variant_leaf] = asdict(product)
                    for kind, resolver in resolvers.items():
                        if resolver and (leaf := resolver.choose(product)):
                            if leaf not in engine.catalog.nodes or leaf.count("/") != 3:
                                raise ValueError("A resolver proposed a path outside the sealed catalogue")
                            count[kind] += 1
                            known[leaf] += 1
                            break
                    else:
                        count["remaining"] += 1
                if count["read"] % 1000 == 0:
                    publish(f"Checking available routes · {name} {count['read']:,}/{count['target']:,}")
        count.update(seconds=monotonic() - began, distinct_catalog_paths=len(known))
        publish(f"Saved route eligibility for {name}", True)
    complete = (list(current["resolver_profile"]) == spec["sources"]
                and all(row["complete"] for row in current["resolver_profile"].values()))
    if declared_variant and any(representative_matches.values()):
        snapshot = folder / f"declared-variant-source-matches-{index:02}.json"
        write_json(snapshot, representative_matches)
        current["private_variant_matches"] = {"path": snapshot.relative_to(ROOT).as_posix(), "sha256": digest(snapshot)}
    current.update(status="measured" if complete else "partial", finished_at=now())
    publish("Saved deterministic route eligibility counts", True)


if __name__ == "__main__":
    main()
