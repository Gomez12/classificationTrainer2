"""Publish a disjoint supervised curriculum of matched supplied-item contrasts."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
from time import monotonic

from framework.datasets.registry import read_jsonl, validate_split_groups
from framework.experiments.runner import now
from framework.methodology.state import digest, identifier, read_json, write_json
from long_trial import TASK, page
from native_review import registered_native_annotations
from role_contrast_audit_trial import corpus
from role_contrast_trial import verified_role_trace
from shortlisted_training_trial import referenced_families, row_keys


def compatible_corpora(base, training, audited):
    """Keep the complete base and attach a common option list only to reviewed roles."""
    by_id = {row["id"]: row for row in base}
    by_group = {}
    for entry in audited:
        group = entry["group"]
        if group in by_group or len(entry["ids"]) != 2 or len(entry["targets"]) != 2:
            raise ValueError("The role trace repeats a group or misstates a contrast")
        by_group[group] = entry
    found = Counter()
    controls = set()
    for row in training:
        group = row["group"]
        if group not in by_group:
            continue
        entry = by_group[group]
        identity = row["id"]
        if row["expected"] is None:
            if group in controls or row["evidence_case"] != "unresolved_role":
                raise ValueError("The group has an unexpected review control")
            controls.add(group)
        elif identity not in entry["ids"] or entry["targets"][entry["ids"].index(identity)] != row["expected"]:
            raise ValueError("The training role target no longer matches the reviewed audit")
        else:
            found[group] += 1
        original = by_id.get(identity)
        if original and any(original[key] != row[key] for key in ("input", "group", "expected", "evidence_key")):
            raise ValueError("The previous training inventory differs from the audited role article")
        by_id[identity] = {**(original or row), "role_contrast": {
            "options": entry["common_options"], "in_base": original is not None,
        }}
    if set(found) != set(by_group) or any(count != 2 for count in found.values()):
        raise ValueError("Some audited training groups lack an exact pairing")
    return list(by_id.values()), len(controls)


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
    current = {"round": number, "hypothesis": spec["hypothesis"], "status": "running",
               "started_at": now(), "device": "cpu", "metrics": {}}

    def publish(phase):
        current.update(phase=phase, updated_at=now())
        write_json(folder / f"result-{number:02}.json", current)
        page(report, session, current)

    publish("Checking the independent role reversal groups against recorded evaluation")
    sources = TASK / "datasets/syntheticdata"
    base = corpus(spec["base_corpus"], sources)
    training = corpus(spec["training_roles"], sources)
    audited = [row for row in verified_role_trace(folder, spec["role_trace"], session) if row["split"] == "training"]
    rows, controls = compatible_corpora(base, training, audited)
    held = list(registered_native_annotations(TASK))
    inventories = {}
    for name in ("goldensynthetic", "golden"):
        for path in sorted((TASK / "datasets/checkdata" / name).glob("*.jsonl")):
            if "replay" not in path.stem:
                held.extend(read_jsonl(path))
                inventories[path.relative_to(TASK).as_posix()] = digest(path)
    validate_split_groups({"training": rows, "evaluation": held}, row_keys)
    train_families = {family for row in rows for family in referenced_families(row)}
    if train_families & {family for row in held for family in referenced_families(row)}:
        raise ValueError("A selected role variant overlaps a reserved evaluation family")
    if len({row["evidence_key"] for row in rows}) != len(rows):
        raise ValueError("The curriculum contains duplicate normalized article evidence")
    if monotonic() >= args.deadline - 10 or datetime.now(timezone.utc) >= datetime.fromisoformat(spec["wall_deadline"]):
        current.update(status="partial", finished_at=now())
        publish("Saved an incomplete role curriculum check")
        return
    filename = identifier(spec["curriculum_id"])
    path = folder / f"{filename}.jsonl"
    with path.open("x", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    additional = [row for row in rows if row.get("role_contrast") and not row["role_contrast"]["in_base"]]
    groups = {row["group"] for row in rows}
    base_groups = {row["group"] for row in base}
    inventory = {
        "records": len(rows), "groups": len(groups), "families": len(train_families),
        "base_records": len(base), "role_groups": len(audited), "role_controls": controls,
        "additional_records": len(additional), "additional_groups": len(groups - base_groups),
        "role_languages": dict(Counter(entry["language"] for entry in audited)),
        "sha256": digest(path),
    }
    metadata = path.with_suffix(".manifest.json")
    write_json(metadata, {**inventory, "dataset_id": filename, "split": "train", "version": "1.0.0",
               "origin_session": spec["session"], "origin_round": number, "base_corpus": spec["base_corpus"],
               "role_corpus": spec["training_roles"], "role_trace": spec["role_trace"],
               "catalog_version": spec["catalog_version"], "catalog_checks": inventories,
               "source_policy": "Independent fictional role variants. Record, evidence and family exclusions apply.",
               "training_options": "Constructed common candidate lists include both independently verified synthetic targets."})
    current.update(status="measured", finished_at=now(), role_curriculum={**inventory,
                   "dataset": path.name, "manifest_sha256": digest(metadata)})
    publish("Saved the supervised product-role training curriculum")


if __name__ == "__main__":
    main()
