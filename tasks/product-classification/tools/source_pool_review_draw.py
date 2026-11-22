"""Materialize a blind, deterministic sample of independently reserved raw articles."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import gzip
import json
from time import monotonic

from framework.experiments.runner import now
from framework.methodology.state import ROOT, digest, identifier, read_json, write_json
from long_trial import TASK, page
from native_review import read_review_manifest


def sample_rank(seed, group):
    return sha256(f"{seed}/{group}".encode()).digest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    spec = read_json(args.spec)
    folder = args.spec.parent
    round_number = spec["round"]
    progress = read_json(folder / "progress.json")
    start = read_json(TASK / "experiments/sessions" / f"{identifier(spec['session'])}-start.json")
    report = TASK / "deliverables/CurrentState" / f"session-{spec['session']}.html"
    selected = defaultdict(list)
    known = set()
    strata = defaultdict(Counter)
    controls = spec["blind_holdout"]
    requested = controls["source_quotas"]
    previously_reviewed = set()
    for descriptor in controls.get("previous_reviews", []):
        review = read_review_manifest(TASK, descriptor)
        if (review["selection"].get("pools") != controls["pools"]
                or review["catalog_version"] != spec["catalog_version"]
                or review["source_sha256"] != start["source_profile"][review["source_name"]]["sha256"]):
            raise ValueError("A previous review belongs to a different holdout inventory")
        previously_reviewed.update(row["group_sha256"] for row in review["records"].values())
    for name, checksum in sorted(controls["pools"].items()):
        manifest_path = TASK / "datasets/source-pools" / f"{identifier(name)}.manifest.json"
        if digest(manifest_path) != checksum:
            raise ValueError(f"The frozen pool manifest changed: {name}")
        manifest = read_json(manifest_path)
        if (manifest["id"] != name or manifest["catalog_version"] != spec["catalog_version"]
                or manifest["runtime_release"] != spec["bundle"]
                or manifest["runtime_manifest_sha256"] != spec["reference"]["manifest_sha256"]):
            raise ValueError("Reserved groups belong to a different reader or catalog")
        for source, info in manifest["source_inventory"].items():
            if info["sha256"] != start["source_profile"][source]["sha256"]:
                raise ValueError("The source export differs from the holdout's draw")
        pool = manifest["pools"]["evaluation_holdout"]
        path = ROOT / manifest["storage"] / pool["path"]
        if not path.resolve().is_relative_to(ROOT / ".artifacts/source-pools") or digest(path) != pool["sha256"]:
            raise ValueError("The reserved evaluation archive changed")
        count = 0
        with gzip.open(path, "rt", encoding="utf-8") as file:
            for line in file:
                if monotonic() >= args.deadline - 12:
                    raise TimeoutError("Could not verify the complete frozen holdout inventory")
                row = json.loads(line)
                group = row["group_key"]
                if (group in known or row["label_status"] != "unreviewed" or "unverified_supplier_hint" in row
                        or row["article"]["reason"] or not row["article"]["product_id"]):
                    raise ValueError("The reserved pool has duplicate identities, outcome hints or invalid articles")
                known.add(group)
                count += 1
                source = row["source_file"]
                article = row["article"]
                strata[source][article["language"]] += 1
                if source in requested and group not in previously_reviewed:
                    selected[source].append((sample_rank(spec["sample_seed"], group), group, article))
        if count != pool["groups"]:
            raise ValueError("The evaluation pool is incomplete")
    if not previously_reviewed.issubset(known):
        raise ValueError("A previous group is missing from the sealed holdout")
    snapshots = {}
    counts = {}
    for number, (source, target) in enumerate(sorted(requested.items()), 1):
        available = selected[source]
        if type(target) is not int or not 1 <= target <= len(available):
            raise ValueError("The source quota exceeds available independent groups")
        available.sort(key=lambda item: item[0])
        rows = [{"normalized": article, "group_sha256": group, "stratum": article["language"],
                 "source_label": "masked"} for _, group, article in available[:target]]
        if len({row["normalized"]["location"] for row in rows}) != len(rows):
            raise ValueError("The source sample has duplicate locators")
        storage = folder / f"holdout-draw-{round_number:02}-{number:02}.json"
        data = start["source_profile"][source]
        write_json(storage, {"source": source, "source_sha256": data["sha256"], "source_counts": data,
            "normalized_with_release": spec["bundle"], "manifest_sha256": spec["reference"]["manifest_sha256"],
            "selection": {"candidate_codes_masked": True, "source_outcomes_masked": True,
                          "method": "Lowest seeded group hashes in each sealed eval source; review before inference.",
                          "seed": spec["sample_seed"], "pools": controls["pools"],
                          **({"excluded_previous_groups": len(previously_reviewed)}
                             if previously_reviewed else {})}, "articles": rows})
        snapshots[source] = {"path": storage.relative_to(ROOT).as_posix(), "sha256": digest(storage)}
        counts[source] = len(rows)
    result = {
        "round": round_number, "hypothesis": spec["hypothesis"], "status": "measured", "metrics": {},
        "updated_at": now(), "device": "cpu", "release_eligible": False,
        "phase": "Independent masked review sample is ready",
        "private_source_snapshots": snapshots,
        "source_pool_holdout": {"groups_examined": len(known), "previously_reviewed": len(previously_reviewed),
                                "by_source_language": strata, "selected": counts,
                                "references_before_inference": 0},
    }
    write_json(folder / f"result-{round_number:02}.json", result)
    page(report, progress, result)


if __name__ == "__main__":
    main()
