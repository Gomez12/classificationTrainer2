"""Freeze Teacher annotations against the source and the pinned catalog."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

from catalog_breadth_data import Catalog, ROOT, TASK, registered_families
from framework.methodology.state import digest, identifier, read_json, write_json
from framework.release_management.releases import verify
from native_review import cached_source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session")
    parser.add_argument("round", type=int)
    parser.add_argument("review_id")
    parser.add_argument("annotations", type=Path)
    parser.add_argument("--source", help="Select a source from a multi-source sampling run")
    args = parser.parse_args()
    session = identifier(args.session)
    review_id = identifier(args.review_id)
    progress = read_json(ROOT / ".artifacts" / session / "progress.json")
    run = next((row for row in progress["rounds"] if row["round"] == args.round), None)
    if not run or run["status"] != "measured" or not run.get("teacher_review"):
        raise ValueError("Complete and review the source materialization before registering references")
    descriptor = (run["private_source_snapshots"][args.source] if args.source
                  else run["private_supplier_snapshot"])
    snapshot_path = (ROOT / descriptor["path"]).resolve()
    if not snapshot_path.is_relative_to(ROOT / ".artifacts" / session) or digest(snapshot_path) != descriptor["sha256"]:
        raise ValueError("The normalized source sample checksum changed")
    snapshot = read_json(snapshot_path)
    if args.source and snapshot["source"] != args.source:
        raise ValueError("The selected snapshot belongs to another source")
    release = identifier(snapshot.get("normalized_with_release") or run["reference"]["release"])
    bundle = ROOT / ".artifacts/releases/product-classification" / release
    manifest = verify(bundle)
    snapshot_manifest = snapshot.get("manifest_sha256") or snapshot["parser_manifest_sha256"]
    if digest(bundle / "manifest.json") != snapshot_manifest:
        raise ValueError("The sealed source runtime has changed")
    catalog_file = bundle / manifest["catalog"]["path"]
    catalog = Catalog(catalog_file)
    index = defaultdict(set)
    for leaf in catalog.leaves:
        index[leaf.rsplit("/", 1)[1]].add(leaf)
    prior = registered_families({})
    evidence = args.annotations.read_text(encoding="utf-8").splitlines()
    if not snapshot["articles"] or len(evidence) != len(snapshot["articles"]):
        raise ValueError("Provide one annotation for each frozen group")
    records = {}
    for number, (text, row) in enumerate(zip(evidence, snapshot["articles"], strict=True), 1):
        sequence, label, cluster, rationale = text.split("\t", 3)
        if int(sequence) != number or not cluster or not rationale:
            raise ValueError(f"Malformed provisional annotation {number}")
        expected = None
        if label in index and len(index[label]) == 1:
            expected, = index[label]
        status = "provisional_exact" if expected else label
        if not expected and status not in {"unresolved", "insufficient"}:
            raise ValueError(f"Expected a unique catalog leaf or an unresolved status in annotation {number}")
        product = row["normalized"]
        family = expected.rsplit("/", 1)[0] if expected else None
        if product["location"] in records:
            raise ValueError("Repeated native source locator")
        records[product["location"]] = {
            "expected": expected, "validation_status": status, "rationale": rationale, "stratum": row["stratum"],
            "group_sha256": row["group_sha256"], "evidence_sha256": sha256(product["evidence"].encode()).hexdigest(),
            "evaluation_group": sha256(f"{snapshot['source']}/{cluster}".encode()).hexdigest(),
            "family_seen_in_prior_data": family in prior if family else None,
        }
    selection = snapshot.get("selection") or {
        "candidate_codes_masked": all(row.get("source_label") == "masked" for row in snapshot["articles"]),
        "method": "Source group sample stratified by normalized article descriptions and properties",
        "seed": snapshot["retrieval_seed"],
    }
    source_records = snapshot.get("source_counts") or progress["source_profile"][snapshot["source"]]
    if "normalized_with_release" not in snapshot:
        derived = snapshot_path.with_name(f"{review_id}-native-snapshot.json")
        write_json(derived, {**snapshot, "normalized_with_release": release, "manifest_sha256": snapshot_manifest,
                             "source_counts": source_records, "selection": selection,
                             "derived_from": {"path": descriptor["path"], "sha256": descriptor["sha256"]}})
        descriptor = {**descriptor, "path": derived.relative_to(ROOT).as_posix(), "sha256": digest(derived)}
    sampling_basis = ("Predicted catalog codes were masked during reference labeling."
                      if selection.get("candidate_codes_masked")
                      else "Supplier annotations were used only for sampling strata.")
    review = {
        "id": review_id, "split": "teacher_native_review", "status": "provisional",
        "source_name": snapshot["source"], "source_sha256": snapshot["source_sha256"],
        "source_records": source_records["articles"], "normalized_with_release": release,
        "catalog_version": catalog.version, "catalog_sha256": digest(catalog_file), "snapshot": descriptor,
        "selection": selection, "origin_session": session, "origin_round": args.round,
        "label_basis": "Teacher review of the article evidence and official multilingual catalog, before model evaluation. "
                       + sampling_basis,
        "records": records,
    }
    cached_source(review, descriptor)
    output = TASK / "experiments/candidates/native" / f"{review_id}.json"
    if output.exists():
        raise FileExistsError(output)
    write_json(output, review)
    counts = Counter(row["validation_status"] for row in records.values())
    families = {row["expected"].rsplit("/", 1)[0] for row in records.values() if row["expected"]}
    print(f"{dict(counts)}; {len(families)} families ({len(families - prior)} newly covered)")
    print(output.relative_to(ROOT), digest(output))


if __name__ == "__main__":
    main()
