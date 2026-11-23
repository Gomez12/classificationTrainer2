"""Bind independently reviewed outcomes to frozen normalized source snapshots."""

import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path

from framework.experiments.runner import now
from framework.methodology.state import ROOT, digest, identifier, read_json, write_json
from long_trial import TASK, page
from native_review import cached_source, registered_native_annotations


STATUSES = {"insufficient": "evidence_control", "unresolved": "unresolved"}


def hashed(text):
    return sha256(text.encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    spec = read_json(args.spec)
    folder = args.spec.parent
    progress = read_json(folder / "progress.json")
    controls = spec["frozen_review"]
    draw_round = controls.get("draw_round", 1)
    draw = progress["rounds"][draw_round - 1]
    if draw["status"] != "measured" or not draw.get("teacher_review"):
        raise ValueError("The earlier blinded draw requires a completed Teacher review")
    dashboard = TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html"
    catalog = TASK / "references/catalogs" / f"{identifier(spec['catalog_version'])}.json.gz"
    if digest(catalog) != controls["catalog_sha256"]:
        raise ValueError("The official catalog differs from the reviewed version")
    with gzip.open(catalog, "rt", encoding="utf-8") as stream:
        nodes = json.load(stream)["nodes"]
    leaves = {leaf.rsplit("/", 1)[-1]: leaf for leaf in nodes if leaf.count("/") == 3}
    known = list(registered_native_annotations(TASK))
    old_families = {record["expected"].rsplit("/", 1)[0] for record in known if record["expected"]}
    earlier_evidence = {record.get("evidence_sha256") for record in known}
    seed = spec["sample_seed"]
    candidates = TASK / "experiments/candidates/native"
    counts = defaultdict(Counter)
    families = defaultdict(set)
    inventories = {"development": {}, "confirmation": {}}
    group_splits = {}
    original_groups = set()
    excluded = Counter()
    seen_evidence = set()
    receipts = []
    for key, descriptor in sorted(controls["annotation_files"].items()):
        prefix = f"annotations-{draw_round:02}" if draw_round != 1 else "annotations"
        review_path = folder / f"{prefix}-{int(key):02}.tsv"
        if digest(review_path) != descriptor["sha256"]:
            raise ValueError("The independently authored annotations changed")
        annotations = {}
        for row in review_path.read_text(encoding="utf-8").splitlines():
            ordinal, answer, rationale = row.split("\t", 2)
            if ordinal in annotations or not rationale.strip() or (answer not in STATUSES and answer not in leaves):
                raise ValueError("Invalid or repeated source annotation")
            annotations[ordinal] = (answer, rationale)
        snapshot_path = folder / f"holdout-draw-{draw_round:02}-{int(key):02}.json"
        reviewed_snapshot = read_json(snapshot_path)
        source = reviewed_snapshot["source"]
        archive = draw["private_source_snapshots"][source]
        if (digest(snapshot_path) != archive["sha256"] or ROOT / archive["path"] != snapshot_path
                or len(annotations) != len(reviewed_snapshot["articles"])):
            raise ValueError("Reviewed inputs differ from the blinded draw")
        source_groups = defaultdict(dict)
        related = controls.get("related_records", {}).get(key, {})
        excluded_related = controls.get("exclude_related_records", {}).get(key, {})
        if not (related.keys() | excluded_related.keys()) <= annotations.keys():
            raise ValueError("Every declared variant relationship must reference a reviewed article")
        for ordinal, item in enumerate(reviewed_snapshot["articles"], 1):
            article = item["normalized"]
            group = item["group_sha256"]
            if group in original_groups or item["source_label"] != "masked":
                raise ValueError("Repeated or unmasked held-out product group")
            original_groups.add(group)
            evidence_key = hashed(article["evidence"])
            if draw_round != 1:
                reason = ("manual_near_duplicate" if str(ordinal) in excluded_related else
                          "repeated_evidence" if evidence_key in earlier_evidence or evidence_key in seen_evidence else None)
                if reason:
                    excluded[reason] += 1
                    continue
                seen_evidence.add(evidence_key)
            alias = related.get(str(ordinal))
            evaluation_group = hashed(f"{source}/{alias}") if alias else group
            answer, rationale = annotations[str(ordinal)]
            leaf = leaves.get(answer)
            family = leaf.rsplit("/", 1)[0] if leaf else None
            source_groups[evaluation_group][article["location"]] = {
                "expected": leaf, "validation_status": "provisional_exact" if leaf else STATUSES[answer],
                "rationale": rationale, "stratum": item["stratum"], "group_sha256": group,
                "evaluation_group": evaluation_group, "evidence_sha256": evidence_key,
                "family_seen_in_prior_data": family in old_families if family else None,
            }
        order = sorted(source_groups, key=lambda group: hashed(f"{seed}/{group}"))
        reserved = set(order[:round(0.30 * len(order))])
        for split in inventories:
            merged = {}
            for group in order:
                if (group in reserved) != (split == "confirmation"):
                    continue
                if group in group_splits:
                    raise ValueError("Repeated evaluation group across source manifests")
                group_splits[group] = split
                merged.update(source_groups[group])
            if not merged:
                raise ValueError("The paired split contains no source records")
            for item in merged.values():
                counts[split][item["validation_status"]] += 1
                counts[split]["records"] += 1
                counts[split]["related_variants"] += item["evaluation_group"] != item["group_sha256"]
                if item["expected"]:
                    families[split].add(item["expected"].rsplit("/",1)[0])
            wave = f"{spec['session']}-draw-{draw_round:02}" if draw_round != 1 else spec["session"]
            name = f"{wave}-{split}-source-{int(key):02}"
            manifest_path = candidates / f"{name}.json"
            if manifest_path.exists():
                raise FileExistsError(manifest_path)
            manifest = {
                "id": name, "split": "teacher_native_review", "partition": split, "status": "provisional",
                "source_name": source, "source_sha256": reviewed_snapshot["source_sha256"],
                "source_records": reviewed_snapshot["source_counts"]["articles"],
                "normalized_with_release": spec["bundle"],
                "catalog_version": spec["catalog_version"], "catalog_sha256": controls["catalog_sha256"],
                "snapshot": archive, "selection": reviewed_snapshot["selection"],
                "origin_session": spec["session"], "origin_round": draw["round"],
                "label_basis": "Teacher labels and rationales were written from official catalog descriptions and masked source evidence before model inference.",
                "annotation_sha256": descriptor["sha256"], "partition_seed": seed, "records": merged,
            }
            cached_source(manifest, archive)
            receipts.append((manifest_path, manifest, split, source))
    for path, manifest, split, source in receipts:
        write_json(path, manifest)
        panel_prefix = f"eight_hour_draw_{draw_round:02}" if draw_round != 1 else "eight_hour"
        inventories[split][f"{panel_prefix}_{split}_{len(inventories[split]) + 1:02}"] = {
            "count": len(manifest["records"]), "label": f"New blinded source {split} · {source}",
            "native_review": {"file": path.name, "sha256": digest(path)},
        }
    for split, values in counts.items():
        values["groups"] = sum(assigned == split for assigned in group_splits.values())
        values["families"] = len(families[split])
        values["families_absent_from_prior_native"] = len(families[split] - old_families)
    result = {"round": spec["round"], "hypothesis": spec["hypothesis"], "metrics": {}, "status": "measured",
              "updated_at": now(), "device": "cpu", "release_eligible": False,
              "phase": "Saved reviewed article manifests and a group-disjoint confirmation panel",
              "native_review_freeze": {"splits": counts, "panels": inventories,
                                       "raw_groups": len(original_groups), "groups": len(group_splits),
                                       "families": len(set.union(*families.values())), "excluded_related": excluded}}
    write_json(folder / f"result-{spec['round']:02}.json", result)
    page(dashboard, progress, result)


if __name__ == "__main__":
    main()
