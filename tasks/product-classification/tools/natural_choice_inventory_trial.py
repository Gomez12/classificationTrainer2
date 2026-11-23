"""Seal only independently reviewed natural training evidence that passes split checks."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
from time import monotonic

from archive_trial import reader
from framework.experiments.runner import now
from framework.methodology.state import ROOT, digest, identifier, read_json, write_json
from framework.release_management.releases import verify
from long_trial import TASK, page
from native_review import registered_native_annotations
from role_expansion_search import ROLE_REPLACEMENT_MODE, RoleExpansionSearch
from source_shaped_curriculum_trial import evaluation_families
from source_training_receipt_trial import checked_asset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    spec = read_json(args.spec)
    folder, number = args.spec.parent, spec["round"]
    progress = read_json(folder / "progress.json")
    config = spec["natural_training_inventory"]
    bundle = ROOT / ".artifacts/releases/product-classification" / identifier(spec["bundle"])
    manifest = verify(bundle)
    if digest(bundle / "manifest.json") != spec["reference"]["manifest_sha256"]:
        raise ValueError("Natural labeling evaluation requires the pinned source reader")
    package = "natural_choice_training_inventory"
    reader(bundle, package)
    runtime = import_module(f"{package}.classifier")
    normalized_product = import_module(f"{package}.ingest").Product
    classifier = runtime.Classifier(bundle, method="lexical-v2")
    classifier.warm()
    catalog = classifier.catalog
    lexical = runtime.MachineFunctionSearch(catalog, classifier.search)
    role = RoleExpansionSearch(catalog, classifier.search, ROLE_REPLACEMENT_MODE).attach(lexical)
    reserved_families = evaluation_families()
    reserved_keys = {key for entry in registered_native_annotations(TASK)
                     for name in ("group_sha256", "evidence_sha256", "evaluation_group")
                     if (key := entry.get(name))}
    origins, rows = [], []
    counts, groups, families, evidence_seen = Counter(), set(), set(), set()
    by_source = defaultdict(Counter)
    for receipt_round in config["receipt_rounds"]:
        earlier = progress["rounds"][receipt_round - 1]
        if earlier["status"] != "measured" or not earlier.get("teacher_review"):
            raise ValueError("Every source reference receipt requires a completed Teacher review")
        descriptor = earlier["natural_training_receipt"]["local_receipt"]
        receipt = checked_asset(folder, descriptor)
        original = checked_asset(folder, receipt["sample"])
        raw = {row["group"]: row for row in original["rows"]}
        origins.append({"round": receipt_round, "receipt": descriptor, "source": receipt["sample"]})
        for row in receipt["records"]:
            if monotonic() >= args.deadline - 10:
                raise TimeoutError("Natural training evidence check did not complete")
            group = row["group"]
            source = raw[group]
            evidence_key = sha256(source["evidence"].encode()).hexdigest()
            if evidence_key != row["evidence_sha256"]:
                raise ValueError("Source text differs from the independently reviewed text")
            source_counts = by_source[row["source"]]
            if group in groups:
                raise ValueError("The source review groups are repeated")
            groups.add(group)
            counts["reviewed_groups"] += 1
            source_counts["reviewed_groups"] += 1
            expected = row["label"]
            if not expected:
                counts["only_family_or_unresolved"] += 1
                continue
            counts["manual_exact"] += 1
            family = expected.rsplit("/", 1)[0]
            if family in reserved_families or group in reserved_keys or evidence_key in reserved_keys:
                counts["excluded_evaluation_overlap"] += 1
                source_counts["excluded_evaluation_overlap"] += 1
                continue
            if evidence_key in evidence_seen:
                counts["repeated_evidence"] += 1
                continue
            if expected not in catalog.nodes or expected.count("/") != 3:
                raise ValueError("An exact label is outside the pinned hierarchy")
            product = normalized_product(source["source"], f"group:{group}", group, None,
                                         source["evidence"], source["language"])
            candidates = role.retrieve_product(product, 8)
            viable = len(candidates) >= 2 and expected in dict(candidates)
            counts["eligible_training"] += 1
            counts["supported_by_role_shortlist"] += viable
            counts["not_supported_by_role_shortlist"] += not viable
            source_counts["eligible_training"] += 1
            source_counts["supported_by_role_shortlist"] += viable
            families.add(family)
            evidence_seen.add(evidence_key)
            rows.append({"id": f"NATIVE-TRAIN-{group}", "group": group, "evidence_key": evidence_key,
                         "catalog_family": family, "expected": expected, "language": source["language"],
                         "format": "normalized_native", "label_status": "teacher_provisional_training",
                         "source_profile": "reviewed-natural-training", "model_evidence": source["evidence"],
                         "source": source["source"], "origin_round": receipt_round, "origin_pool": row["origin_pool"],
                         "ready_for_choice_training": viable})
    path = folder / f"reviewed-natural-inventory-{number:02}.jsonl"
    with path.open("x", encoding="utf-8") as stream:
        for item in rows:
            stream.write(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n")
    result = {"round": number, "hypothesis": spec["hypothesis"], "metrics": {}, "status": "measured",
              "updated_at": now(), "device": "cpu", "release_eligible": False,
              "phase": "Verified natural training eligibility, protected families and exact candidate availability",
              "reviewed_natural_inventory": {"counts": counts, "by_source": by_source, "families": len(families),
                "reserved_families": len(reserved_families), "origins": origins,
                "private_inventory": {"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)}}}
    write_json(folder / f"result-{number:02}.json", result)
    page(TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html", progress, result)


if __name__ == "__main__":
    main()
