"""Verify the independent training extension and package it with the existing corpus."""

import argparse
from collections import Counter
from itertools import chain
from pathlib import Path
from shutil import copyfileobj
import sys
from tempfile import TemporaryDirectory
from time import monotonic

from breadth_retrieval import normalized_rows
from catalog_coverage import GOLDEN, SUPPLEMENT, CatalogPaths, build, caption_text, layout, validate_signatures
from development_scale import persist
from framework.methodology.state import ROOT, digest, read_json, write_json
from golden_scale import parse_batch
from hill_model import assert_inputs
from teacher import CATALOG, FOLDER, RELEASE, RELEASE_HASH, SOURCE_TASK, update_current
from training_evidence_identity import training_evidence_key
from training_scale_scope import family, partition_guards


DATASET = "dirtyinput-grounded-training-catalog-expanded-v1"


def audit_training_row(row, valid_leaves, protected, blocked):
    labels = [row["expected"]] if row["expected"] else row["possible_leaves"]
    if (not row["cues_preserved"] or row["group"] in protected or len(set(labels)) != (1 if row["expected"] else 2)
            or any(leaf not in valid_leaves or leaf in blocked or family(leaf) != row["group"] for leaf in labels)):
        raise ValueError(f"Invalid or protected training label: {row['id']}")


def evidence_keys(descriptors):
    return {training_evidence_key(row) for descriptor in descriptors for row in normalized_rows(descriptor)}


def alternate_layouts(previous, supplement, catalog, reader, folder):
    missing = set(previous["unrepresented_admissible_leaves"])
    fixtures = []
    for raw in normalized_rows(supplement["raw"]):
        if raw["expected"] in missing:
            locale = raw["language"]
            fixtures.append({**raw, "id": f"{raw['id']}-alternate", "layout": "alternate supplier detail placement",
                             "input": layout(raw["validation_paths"], locale, 1, "train")})
    paths = CatalogPaths(catalog)
    rejected = Counter()
    records = []
    with TemporaryDirectory(dir=folder) as work:
        for raw, row in parse_batch(fixtures, catalog, reader, Path(work), rejected):
            row.update({key: raw[key] for key in ("split", "reference_leaf", "validation_paths")})
            validate_signatures(row, paths)
            records.append(row)
    if rejected or {row["expected"] for row in records} != missing:
        raise ValueError("An alternate layout lost a required classification")
    return records, persist(folder / "alternate-training-input.jsonl.gz", fixtures)


def extend(config, catalog, reader):
    started = monotonic()
    parent_path = ROOT / config["parent_manifest"]
    parent = read_json(parent_path)
    golden_path = ROOT / config["golden_receipt"]
    golden = read_json(golden_path)
    if golden["training_eligible"] or golden["id"] != GOLDEN:
        raise ValueError("Expected the protected all-catalog coverage archive")
    guard = read_json(ROOT / config["fit_guard"])
    protected, blocked, _ = partition_guards(config, catalog)
    if protected != set(guard["family_ids"]) or blocked != set(guard["blocked_leaves"]):
        raise ValueError("Existing protected families or translated aliases have changed")
    valid_leaves = set(catalog.leaves)
    held = evidence_keys([*config["evaluation_evidence"], golden["evidence"]])
    keys, ids, leaves, groups = set(), set(), set(), set()
    counts = Counter()
    for row in normalized_rows(parent):
        audit_training_row(row, valid_leaves, protected, blocked)
        key = training_evidence_key(row)
        if key in held or key in keys or row["id"] in ids:
            raise ValueError(f"Training identity or evidence overlaps in the published parent: {row['id']}")
        keys.add(key)
        ids.add(row["id"])
        groups.add(row["group"])
        if row["expected"]:
            leaves.add(row["expected"])
        counts["exact" if row["expected"] else "review"] += 1
        if len(ids) % 200_000 == 0:
            update_current(phase=f"Audited {len(ids):,} inherited training cases",
                           breadth_datasets={"verified inherited cases": len(ids)})
    if (len(ids), counts["exact"], counts["review"], len(leaves), len(groups)) != (
            parent["records"], parent["exact"], parent["review_controls"], parent["leaves"], parent["families"]):
        raise ValueError("The inherited training archive does not match its published inventory")
    folder, alternatives, recovery_input = FOLDER, [], None
    if "previous_build" not in config:
        index_path = FOLDER / "parent-training-catalog-index.json"
        write_json(index_path, {"leaf_ids": sorted(leaves), "family_ids": sorted(groups), "parent_sha256": parent["sha256"]})
        build({**config, "split": "train", "parent_index": index_path.relative_to(ROOT).as_posix()}, catalog, reader)
    supplement = read_json(FOLDER / f"{SUPPLEMENT}-build.json")
    if "previous_build" in config:
        folder = FOLDER / "training-recovery"
        folder.mkdir(exist_ok=False)
        previous = read_json(ROOT / config["previous_build"])
        if previous["supplement_proposals"] != supplement["evidence"]:
            raise ValueError("The supplemental input changed after the first audit")
        alternatives, recovery_input = alternate_layouts(previous, supplement, catalog, reader, folder)
    profiles, formats, languages, origins = (Counter() for _ in range(4))
    added_leaves, added_groups, accepted, duplicates = set(), set(), [], Counter()
    for row in chain(normalized_rows(supplement["evidence"]), alternatives):
        audit_training_row(row, valid_leaves, protected, blocked)
        if row["id"] in ids:
            raise ValueError(f"Duplicate product identity: {row['id']}")
        key = training_evidence_key(row)
        if key in held or key in keys:
            duplicates["held_out" if key in held else "train_word_fold"] += 1
            continue
        if not row["expected"] or row["split"] != "train":
            raise ValueError("The supplement must consist of exact training rows")
        ids.add(row["id"])
        keys.add(key)
        accepted.append(row)
        added_leaves.add(row["expected"])
        added_groups.add(row["group"])
        origins[row["scope_evidence"]] += 1
        formats[row["format"]] += 1
        languages[row["fixture_language"]] += 1
        profiles[row["source"]] += 1
    if duplicates["held_out"]:
        raise ValueError("The generated training evidence intersects an evaluation archive")
    all_leaves = leaves | added_leaves
    if recovery_input and all_leaves != valid_leaves - blocked:
        raise ValueError("The updated set does not represent every admissible category")
    shard = persist(folder / f"{DATASET}-supplement.jsonl.gz", accepted)
    combined = folder / f"{DATASET}.jsonl.gz"
    with combined.open("xb") as output:
        for part in (parent, shard):
            with (ROOT / part["path"]).open("rb") as source:
                copyfileobj(source, output, length=1024 * 1024)
    receipt = {
        "id": DATASET, "version": "1", "split": "train", "training_eligible": True,
        "catalog_version": catalog.version, "catalog_sha256": digest(CATALOG),
        "path": combined.relative_to(ROOT).as_posix(), "sha256": digest(combined),
        "records": len(ids), "exact": parent["exact"] + len(accepted), "review_controls": parent["review_controls"],
        "families": len(groups | added_groups), "family_ids": sorted(groups | added_groups), "leaves": len(all_leaves),
        "admissible_leaves": len(valid_leaves - blocked),
        "added_cases": len(accepted), "added_leaves": len(added_leaves - leaves), "added_families": len(added_groups - groups),
        "added_origins": origins, "added_formats": formats, "added_languages": languages, "added_source_shapes": profiles,
        "shards": [*parent["shards"], {**shard, "exact": len(accepted), "review_controls": 0}],
        "supplement_input": supplement["raw"], "supplement_proposals": supplement["evidence"],
        "filtering": duplicates, "fit_guard": config["fit_guard"],
        "scope": supplement["scope"], "scope_sha256": supplement["scope_sha256"],
        "parent_manifest": config["parent_manifest"],
        "parent_normalized": {key: parent[key] for key in ("path", "sha256", "records")},
        "protected_golden_evidence": golden["evidence"],
        "protected_manifests": config["evaluation_manifests"],
        "unrepresented_admissible_leaves": sorted(valid_leaves - blocked - all_leaves),
        "seconds": monotonic() - started,
    }
    if recovery_input:
        receipt["alternate_training_input"] = recovery_input
    output = folder / f"{DATASET}-build.json"
    write_json(output, receipt)
    update_current(phase=f"Packaged {receipt['records']:,} independent training cases",
                   breadth_datasets={"training records": receipt["records"], "new training cases": receipt["added_cases"],
                                     "new training leaves": receipt["added_leaves"], "covered training leaves": receipt["leaves"]},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


def verify(config, catalog):
    from hill_fit import training_order

    started = monotonic()
    paths = CatalogPaths(catalog)
    golden = read_json(ROOT / config["golden_receipt"])
    dataset = read_json(ROOT / config["training_receipt"])
    guard = read_json(ROOT / config["fit_guard"])
    covered, nominal, cases, gold_keys = Counter(), set(), set(), set()
    raw_rows = {row["id"]: row for row in normalized_rows(golden["raw"])}
    if len(raw_rows) != golden["raw"]["records"]:
        raise ValueError("The raw fixture archive repeats a product identity")
    for row in normalized_rows(golden["evidence"]):
        validate_signatures(row, paths)
        raw = raw_rows.pop(row["id"])
        if any(raw[key] != row[key] for key in ("expected", "possible_leaves", "reference_leaf", "validation_paths")):
            raise ValueError(f"Normalized fixture differs from its authored reference: {row['id']}")
        key = caption_text(row["evidence"])
        if row["split"] != "golden" or row.get("training_eligible"):
            raise ValueError("Golden evidence cannot be fitted")
        if key in cases or row["expected"] != row["reference_leaf"] or row["id"] in nominal:
            raise ValueError(f"Repeated or inconsistent Golden Synthetic evidence: {row['id']}")
        nominal.add(row["id"])
        cases.add(key)
        covered[row["reference_leaf"]] += 1
        gold_keys.add(training_evidence_key(row))
    if raw_rows or set(covered) != set(catalog.leaves) or set(covered.values()) != {2}:
        raise ValueError("Golden Synthetic must contain two verified fixtures for every leaf")
    blocked = set(guard["blocked_leaves"])
    exclusion = set(guard["family_ids"])
    valid_leaves = set(catalog.leaves)
    sample, pool = training_order(normalized_rows(dataset), 23, set(), exclusion, 128)
    if pool["pool_rows"] != dataset["records"] or len(sample) != 128:
        raise ValueError("The runtime training loader could not read the complete archive")
    shard = dataset["shards"][-1]
    for row in normalized_rows(shard):
        audit_training_row(row, valid_leaves, exclusion, blocked)
        validate_signatures(row, paths)
        if training_evidence_key(row) in gold_keys or row["id"] in nominal:
            raise ValueError(f"Golden evidence was included in the training supplement: {row['id']}")
    report = {"id": config["id"], "catalog_version": catalog.version, "golden_verified": len(nominal),
              "golden_verified_leaves": len(covered), "word_only_golden_collisions": len(nominal) - len(gold_keys),
              "training_loader_rows": pool["pool_rows"], "training_loader_smoke_sample": len(sample),
              "held_out_families": len(exclusion), "held_out_or_alias_leaves": len(blocked),
              "normalization_or_identity_overlap": 0, "model_predictions": 0, "seconds": monotonic() - started}
    output = FOLDER / "catalog-coverage-verification.json"
    write_json(output, report)
    update_current(phase="Verified full Golden coverage and the independent training archive",
                   breadth_datasets={"golden exact references": len(nominal), "golden catalog leaves": len(covered),
                                     "training loader cases": pool["pool_rows"], "protected overlap": 0},
                   provenance={"path": output.relative_to(ROOT).as_posix(), "sha256": digest(output)}, device="cpu")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    if digest(RELEASE / "manifest.json") != RELEASE_HASH:
        raise ValueError("The pinned input reader changed")
    sys.path.insert(0, str(RELEASE))
    sys.path.append(str(SOURCE_TASK / "tools"))
    from runtime.catalog import Catalog
    from runtime.supplier_input import iter_file_products

    catalog = Catalog(CATALOG)
    if config["stage"] == "verify":
        verify(config, catalog)
    else:
        extend(config, catalog, iter_file_products)


if __name__ == "__main__":
    main()
