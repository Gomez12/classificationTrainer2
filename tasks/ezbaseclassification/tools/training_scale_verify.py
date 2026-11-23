"""Verify complete training shards against held-out evidence and the pinned catalog."""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys
from time import monotonic

from breadth_datasets import folding
from breadth_retrieval import normalized_rows
from framework.methodology.state import ROOT, digest, read_json, write_json
from hill_fit import training_order
from hill_model import assert_inputs
from teacher import CATALOG, FOLDER, RELEASE, update_current
from training_evidence_identity import training_evidence_key
from training_scale_scope import family, partition_guards


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    config = read_json(parser.parse_args().config)
    assert_inputs(config)
    started = monotonic()
    dataset = read_json(ROOT / config["dataset"])
    if not dataset["completed_targets"] or dataset["split"] != "train":
        raise ValueError("The published corpus is incomplete or outside the training split")
    sys.path.insert(0, str(RELEASE))
    from runtime.catalog import Catalog

    catalog = Catalog(CATALOG)
    guard = read_json(ROOT / dataset["fit_guard"])
    protected, blocked, _ = partition_guards(config, catalog)
    held_evidence = {training_evidence_key(row) for evidence in config["evaluation_evidence"]
                     for row in normalized_rows(evidence)}
    if protected != set(guard["family_ids"]) or blocked != set(guard["blocked_leaves"]):
        raise ValueError("Published exclusions differ from the registered evaluation scopes")
    scope = read_json(ROOT / dataset["scope"])
    if digest(ROOT / dataset["scope"]) != dataset["scope_sha256"]:
        raise ValueError("The verified supplier scope changed")
    observed_leaves = {row["leaf"] for row in scope["anchors"]}
    observed_shapes = {(family(row["leaf"]), row["source"], row["language"], row["format"]) for row in scope["anchors"]}
    observed_pairs = {(row["format"], row["language"]) for row in scope["anchors"]}
    seen_ids, seen_evidence, groups, leaves = set(), set(), set(), set()
    counts, formats, languages, audit = Counter(), Counter(), Counter(), Counter()
    examples = []
    combined = sha256()

    for ordinal, shard in enumerate(dataset["shards"], 1):
        with (ROOT / shard["path"]).open("rb") as stream:
            while data := stream.read(1024 * 1024):
                combined.update(data)
        part = Counter()
        for row in normalized_rows(shard):
            key = training_evidence_key(row)
            labels = [row["expected"]] if row["expected"] else row["possible_leaves"]
            kind = "exact" if row["expected"] else "review"
            if row["id"] in seen_ids:
                raise ValueError(f"Repeated product identity in the training corpus: {row['id']}")
            if key in held_evidence or key in seen_evidence:
                issue = "protected_evidence" if key in held_evidence else "duplicate_evidence"
                audit[issue] += 1
                if len(examples) < 20:
                    examples.append({"id": row["id"], "expected": row["expected"], "issue": issue})
            if (len(set(labels)) != (1 if row["expected"] else 2) or row["group"] in protected
                or any(label in blocked or label not in catalog.nodes or label.count("/") != 3
                       or family(label) != row["group"] for label in labels)):
                raise ValueError(f"Invalid or protected training label: {row['id']}")
            locale = row["fixture_language"]
            evidence = f" {folding(row['evidence'])} "
            if not row["cues_preserved"] or any(f" {folding(catalog.nodes[label][locale])} " not in evidence
                                                for label in labels):
                raise ValueError(f"A training cue is missing from the normalized record: {row['id']}")
            if row["scope_evidence"] == "verified earlier curriculum":
                if not set(labels) <= observed_leaves:
                    raise ValueError(f"An inherited record is outside the observed training categories: {row['id']}")
                if (row["format"], locale) not in observed_pairs:
                    raise ValueError(f"An inherited record is outside the observed format and language pairs: {row['id']}")
            elif (row["group"], row["source"], locale, row["format"]) not in observed_shapes:
                raise ValueError(f"An input format or category moved outside its observed supplier scope: {row['id']}")
            seen_evidence.add(key)
            seen_ids.add(row["id"])
            groups.add(row["group"])
            if row["expected"]:
                leaves.add(row["expected"])
            part[kind] += 1
            formats[row["format"]] += 1
            languages[locale] += 1
        if part["exact"] != shard["exact"] or part["review"] != shard["review_controls"] or sum(part.values()) != shard["records"]:
            raise ValueError(f"Training shard counts differ from the manifest: {shard['path']}")
        counts.update(part)
        if ordinal % 5 == 0:
            update_current(phase=f"Independently verified {sum(counts.values()):,} training products",
                           breadth_datasets={"training records independently verified": sum(counts.values()),
                                             "verified training shards": ordinal}, device="cpu")
    if (combined.hexdigest() != dataset["sha256"] or digest(ROOT / dataset["path"]) != dataset["sha256"]
        or sum(counts.values()) != dataset["records"] or counts["exact"] != 1000000 or counts["review"] != 50000
        or groups != set(dataset["family_ids"]) or len(leaves) != dataset["leaves"]
        or dict(formats) != dataset["formats"] or dict(languages) != dataset["languages"]):
        raise ValueError("Complete archive does not match the validated training shards")
    sampler = {}
    if not any(audit.values()) and config.get("verify_sampler"):
        planned, sampler = training_order(normalized_rows(dataset), config["seed"], set(), protected, 64)
        if len({row["group"] for row in planned}) != 64 or sampler["pool_rows"] != dataset["records"]:
            raise ValueError("The existing training loader cannot schedule the complete archive")
    report = {"records": sum(counts.values()), "exact": counts["exact"], "review_controls": counts["review"],
              "distinct_evidence": len(seen_evidence), "unique_product_ids": len(seen_ids),
              "shards": len(dataset["shards"]), "families": len(groups), "exact_catalog_leaves": len(leaves),
              "protected_family_overlap": 0, "protected_caption_alias_overlap": 0,
              "protected_evidence_overlap": audit["protected_evidence"], "repeated_evidence": audit["duplicate_evidence"],
              "examples": examples, "verified": not any(audit.values()), "training_loader_check": sampler,
              "formats": formats, "languages": languages, "seconds": monotonic() - started}
    receipt = FOLDER / f"{config['id']}.json"
    write_json(receipt, report)
    phase = ("Verified every training record, partition and shard fingerprint" if report["verified"] else
             "Checked every training record and isolated evidence collisions")
    update_current(phase=phase,
                   breadth_datasets={"training records independently verified": report["records"],
                                     "valid exact references": report["exact"], "review controls": report["review_controls"]},
                   provenance={"path": receipt.relative_to(ROOT).as_posix(), "sha256": digest(receipt)}, device="cpu")


if __name__ == "__main__":
    main()
