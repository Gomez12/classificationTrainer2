"""Draw blinded reviews of proposed labels from the private training pools."""

import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic

from framework.experiments.runner import now
from framework.methodology.state import ROOT, digest, identifier, read_json, write_json
from long_trial import TASK, page
from native_review import registered_native_annotations
from source_shaped_curriculum_trial import evaluation_families


def ordering(seed, group):
    return sha256(f"{seed}/{group}".encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    spec = read_json(args.spec)
    controls = spec["calibration_draw"]
    folder, number = args.spec.parent, spec["round"]
    progress = read_json(folder / "progress.json")
    previous = controls["source_review"]
    receipt = TASK / "experiments/evaluations" / f"{identifier(previous['session'])}.json"
    if digest(receipt) != previous["archive_sha256"]:
        raise ValueError("The prior source evidence run changed")
    original = read_json(receipt)["rounds"][previous["round"] - 1]["source_pool_evidence"]["private_candidates"]
    source = (ROOT / original["path"]).resolve()
    if not source.is_relative_to(ROOT / ".artifacts") or digest(source) != original["sha256"]:
        raise ValueError("The private training candidate archive changed")
    reserved_groups = {row.get("group_sha256") for row in registered_native_annotations(TASK)}
    already_drawn = set()
    for old_round in controls.get("exclude_draw_rounds", []):
        earlier = progress["rounds"][old_round - 1]
        if earlier["status"] != "measured" or not earlier.get("teacher_review"):
            raise ValueError("The excluded group draw must have a completed review")
        descriptor = earlier["training_label_audit"]["private_review"]
        former = (ROOT / descriptor["path"]).resolve()
        if not former.is_relative_to(folder) or digest(former) != descriptor["sha256"]:
            raise ValueError("The original blind training draw changed")
        already_drawn.update(row["group"] for row in read_json(former)["rows"])

    excluded_families = evaluation_families() if controls.get("exclude_reserved_families") else set()
    totals, categories = Counter(), defaultdict(set)
    eligible_inventory = defaultdict(Counter)
    staged = defaultdict(list)
    known = set()
    with gzip.open(source, "rt", encoding="utf-8") as stream:
        for line in stream:
            if monotonic() > args.deadline - 10:
                raise TimeoutError("The training-candidate inventory was not checked completely")
            row = json.loads(line)
            route = row["specificity"]
            if row["group"] in known:
                raise ValueError("The proposal archive repeated a product group")
            known.add(row["group"])
            if row["group"] in reserved_groups:
                raise ValueError("Raw candidate training group occurs in a reserved source review")
            totals[route] += 1
            family = row["leaf"].rsplit("/", 1)[0]
            categories[route].add(family)
            if row["group"] in already_drawn or family in excluded_families:
                continue
            if route in controls["by_route"] and row["source"] in controls["by_source"]:
                staged[route].append(row)
                eligible_inventory[row["source"]][route] += 1
    selected, grouped = [], Counter()
    used_family = set()
    references = {}
    for route, need in controls["by_route"].items():
        if type(need) is not int or need <= 0:
            raise ValueError("A calibration route requires a positive quota")
        rows = sorted(staged[route], key=lambda row: (ordering(spec["sample_seed"], row["group"]), row["group"]))
        for row in rows:
            label = row["leaf"]
            family = label.rsplit("/", 1)[0]
            if family in used_family or grouped[row["source"]] >= controls["by_source"][row["source"]]:
                continue
            identity = row["group"]
            selected.append({k: row[k] for k in ("group", "evidence", "language", "pool", "source")})
            references[identity] = {k: row[k] for k in ("leaf", "specificity", "disposition", "supplier_hint")}
            grouped[row["source"]] += 1
            used_family.add(family)
            need -= 1
            if not need:
                break
    if not selected:
        raise ValueError("No source proposal qualified for blind review")
    selected.sort(key=lambda row: ordering(spec["sample_seed"] + 1, row["group"]))
    sample = folder / f"training-calibration-blind-{number:02}.json"
    hidden = folder / f"training-calibration-proposals-{number:02}.json"
    write_json(sample, {"seed": spec["sample_seed"], "origin": original, "rows": selected})
    write_json(hidden, {"sample_sha256": digest(sample), "masked_proposals": references})
    result = {"round": number, "hypothesis": spec["hypothesis"], "metrics": {}, "status": "measured",
              "updated_at": now(), "device": "cpu", "release_eligible": False,
              "phase": "Selected disjoint private source groups with proposals masked",
              "training_label_audit": {"scanned_groups": len(known), "excluded_blind_groups": len(already_drawn), "label_proposals": totals,
                  "proposed_families": {key: len(value) for key, value in categories.items()},
                  "selected": len(selected), "source_groups": grouped,
                  "excluded_catalog_families": len(excluded_families), "eligible_inventory": eligible_inventory,
                  "selected_proposed_families": len(used_family), "verified_proposals": 0,
                  "private_review": {"path": sample.relative_to(ROOT).as_posix(), "sha256": digest(sample)},
                  "private_proposals": {"path": hidden.relative_to(ROOT).as_posix(), "sha256": digest(hidden)}}}
    write_json(folder / f"result-{number:02}.json", result)
    page(TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html", progress, result)


if __name__ == "__main__":
    main()
