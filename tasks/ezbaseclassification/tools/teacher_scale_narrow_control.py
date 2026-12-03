"""Build a same-size LoRA control with fewer distinct catalog product families."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
from time import perf_counter

from framework.methodology.state import ROOT, digest, read_json, write_json
from teacher_context_prior import verify
from teacher_scale_fit_sample import menus, random_order
from teacher_wide_breadth_dataset import balanced
from teacher_wide_numeric import Catalog


def signature(row):
    return row["language"], row["format"], row["kind"]


def branch(row):
    return row["family"].split("/", 1)[0]


def fit_control(config):
    verify(config)
    started = perf_counter()
    t = config["seed"]
    catalog = Catalog(ROOT/config["catalog"])
    manifest = read_json(ROOT/config["manifest"])
    plan = read_json(ROOT/config["split_plan"])
    reference = read_json(ROOT/config["broad_training"])[:config["same_count"]]
    families = set(list(balanced({row["family"] for row in reference if row["expected"]}, t))[:config["family_budget"]])
    requested = {signature(row) for row in reference}
    pools = defaultdict(list)
    scanned = 0
    for shard in manifest["shards"]:
        path = ROOT / shard["path"]
        if digest(path) != shard["sha256"]:
            raise ValueError("The audited archive changed before sampling")
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                scanned += 1
                if row["family"] in families and signature(row) in requested:
                    pools[signature(row)].append(row)
    if scanned != manifest["records"]:
        raise ValueError("The full sample was not read")
    for variants in pools.values():
        variants.sort(key=lambda row: random_order(t, row["id"]))
    chosen, used = [], set()
    exposure = Counter()
    branch_matched = 0
    for original in reference:
        available = [row for row in pools[signature(original)] if row["id"] not in used]
        if not available:
            raise ValueError("Cannot match language, layout and evidence kind")
        candidate = min(available, key=lambda row:(branch(row)!=branch(original), exposure[row["family"]]))
        branch_matched += branch(candidate) == branch(original)
        chosen.append(candidate)
        exposure[candidate["family"]] += 1
        used.add(candidate["id"])
    result = menus(catalog, chosen, plan, t)
    for original, trial in zip(reference, result, strict=True):
        if original["target"]:
            old_position = trial["target"]-1
            aligned = original["target"]-1
            trial["paths"][old_position], trial["paths"][aligned] = trial["paths"][aligned], trial["paths"][old_position]
            trial["target"] = original["target"]
    if (Counter(signature(row) for row in result) != Counter(signature(row) for row in reference)
            or any(row["target"] != original["target"] for row,original in zip(result,reference,strict=True))):
        raise ValueError("The narrow comparison is not matched")
    outfile = ROOT/config["output"]
    write_json(outfile,result)
    write_json(outfile.with_name("results.json"), {"records":len(result),"rows_in_archive":scanned,
        "broad_families":len({row["family"] for row in reference if row["expected"]}),
        "narrow_families":len({row["family"] for row in result if row["expected"]}),
        "broad_branches":len({branch(row) for row in reference}),
        "narrow_branches":len({branch(row) for row in result}),
        "paired_branch_matches":branch_matched,
        "matched_ordered_features":["language", "source layout", "evidence kind", "target menu position"],
        "training_sha256":digest(outfile),"seconds":perf_counter()-started})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config",type=Path)
    fit_control(read_json(parser.parse_args().config))


if __name__=="__main__":
    main()
