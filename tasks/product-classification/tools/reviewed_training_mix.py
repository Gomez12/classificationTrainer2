"""Materialize and validate the sealed natural-source choice-training pilot."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from framework.datasets.registry import read_jsonl
from framework.methodology.state import ROOT, digest, read_json, write_json

TASK = Path(__file__).resolve().parents[1]
NATURAL_PROFILE = "reviewed-natural-training"


def reviewed_row(row):
    if row.get("source_profile") != NATURAL_PROFILE:
        return False
    evidence = row.get("model_evidence")
    expected = row.get("expected")
    if (row.get("label_status") != "teacher_provisional_training"
            or not isinstance(evidence, str) or not evidence
            or row.get("evidence_key") != sha256(evidence.encode()).hexdigest()
            or not expected or expected.count("/") != 3
            or row.get("catalog_family") != expected.rsplit("/", 1)[0]
            or row.get("format") != "normalized_native"
            or row.get("id") != f"NATIVE-TRAIN-{row['group']}"
            or row.get("ready_for_choice_training") is not True):
        raise ValueError("Expected reviewed, exact natural evidence with a verified shortlist")
    return True


def private_training_dataset(folder, controls, progress):
    earlier = progress["rounds"][controls["inventory_round"] - 1]
    if earlier["status"] != "measured" or not earlier.get("teacher_review"):
        raise ValueError("The natural shortlist inventory must have a completed Teacher review")
    target = folder / controls["dataset"]
    local = target.with_suffix(".manifest.json")
    if (not target.resolve().is_relative_to(folder.resolve())
            or not local.resolve().is_relative_to(folder.resolve())
            or digest(local) != controls["manifest_sha256"]):
        raise ValueError("The local natural curriculum manifest changed")
    metadata = read_json(local)
    report = earlier["reviewed_natural_inventory"]
    if (metadata["inventory"] != report["private_inventory"]
            or metadata["origins"] != report["origins"]
            or metadata["natural_records"] != report["counts"]["supported_by_role_shortlist"]
            or metadata["origin_round"] != earlier["round"]
            or metadata["sha256"] != controls["sha256"]):
        raise ValueError("The local natural curriculum does not match the reviewed inventory")
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("inventory_round", type=int)
    parser.add_argument("synthetic", type=Path)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    folder = args.session.resolve()
    if not folder.is_relative_to(ROOT / ".artifacts"):
        parser.error("Keep raw source-derived records in local artifact storage")
    progress = read_json(folder / "progress.json")
    previous = progress["rounds"][args.inventory_round - 1]
    if previous["status"] != "measured":
        raise ValueError("Natural curriculum expects a verified inventory")
    inventory = previous["reviewed_natural_inventory"]
    descriptor = inventory["private_inventory"]
    path = (ROOT / descriptor["path"]).resolve()
    if not path.is_relative_to(folder) or digest(path) != descriptor["sha256"]:
        raise ValueError("The original inventory differs from its recorded SHA-256")
    source_manifest = read_json(args.synthetic.with_suffix(".manifest.json"))
    if source_manifest["sha256"] != digest(args.synthetic) or source_manifest["ranking"] != "sealed_role":
        raise ValueError("Expected the unmodified audited synthetic curriculum")
    synthetic = read_jsonl(args.synthetic)
    natural = [row for row in read_jsonl(path) if row["ready_for_choice_training"]]
    if any(not reviewed_row(row) for row in natural) or any(row["label_status"] != "synthetic" for row in synthetic):
        raise ValueError("Mixed curriculum received a record outside the permitted training pools")
    if len(natural) != inventory["counts"]["supported_by_role_shortlist"]:
        raise ValueError("The source inventory disagrees with selected records")
    rows = synthetic + natural
    if any(len({row[key] for row in rows}) != len(rows) for key in ("group", "id", "evidence_key")):
        raise ValueError("The mixed curriculum needs independent product groups")
    dataset = folder / args.manifest.name.replace(".manifest.json", ".jsonl")
    with dataset.open("x", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    metadata = {
        "dataset_id": dataset.stem, "split": "train", "version": "1.0.0", "ranking": "sealed_role",
        "catalog_version": source_manifest["catalog_version"], "catalog_sha256": source_manifest["catalog_sha256"],
        "sha256": digest(dataset), "storage": "private_local", "local_path": dataset.relative_to(ROOT).as_posix(),
        "records": len(rows), "synthetic_records": len(synthetic), "natural_records": len(natural),
        "natural_families": len({row["catalog_family"] for row in natural}),
        "origin_session": folder.name, "origin_round": args.inventory_round,
        "synthetic_parent": {"path": args.synthetic.resolve().relative_to(ROOT).as_posix(),
                             "sha256": source_manifest["sha256"]},
        "inventory": descriptor, "origins": inventory["origins"],
        "source_policy": "Use provisional exact Teacher annotations from locked training pools only. "
                         "Require source evidence and product family isolation from evaluation.",
    }
    write_json(dataset.with_suffix(".manifest.json"), metadata)
    write_json(args.manifest, metadata)
    print(json.dumps({key: metadata[key] for key in ("records", "natural_records", "natural_families", "sha256")}))


if __name__ == "__main__":
    main()
