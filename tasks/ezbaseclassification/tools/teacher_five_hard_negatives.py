"""Measure wrong catalog alternatives for reviewed training rows."""

import argparse
from collections import Counter
from pathlib import Path
from random import Random
from time import perf_counter

from framework.methodology.state import ROOT, digest, read_json, write_json
from teacher_five_prompt_order import conversation, score
from teacher_wide_numeric import Catalog, WIDTH, load_model


def mine(model, ids, catalog, row, seed):
    paths = row["paths"]
    if len(paths) != WIDTH or len(set(paths)) != WIDTH or not 0 < row["target"] <= WIDTH:
        raise ValueError(f"Invalid labeled training menu: {row['id']}")
    target = row["source_leaf"]
    if paths[row["target"] - 1] != target:
        raise ValueError(f"Training label disagrees with target: {row['id']}")
    sequence = paths.copy()
    Random(f"{seed}:{row['id']}").shuffle(sequence)
    original, _ = score(model, ids, conversation(catalog, row, "reference"))
    alternate, _ = score(model, ids, conversation(catalog, {**row, "paths": sequence}, "reference"))
    rotated = dict(zip(sequence, alternate[1:], strict=True))
    ranked = sorted(((path, (value + rotated[path]) / 2)
                     for path, value in zip(paths, original[1:], strict=True)),
                    key=lambda item: (-item[1], item[0]))
    competitor, value = next(item for item in ranked if item[0] != target)
    same_family = target.rsplit("/", 1)[0] == competitor.rsplit("/", 1)[0]
    target_score = (original[row["target"]] + rotated[target]) / 2
    return {"id": row["id"], "origin": row["origin"], "family": row["family"], "expected": target,
            "competitor": competitor, "competitor_position": paths.index(competitor) + 1,
            "correct_minus_competitor": target_score - value,
            "correct_minus_review": target_score - (original[0] + alternate[0]) / 2,
            "same_family": same_family}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = read_json(parser.parse_args().config)
    for name, checksum in config["inputs"].items():
        if digest(ROOT / name) != checksum:
            raise ValueError(f"Input changed: {name}")
    started = perf_counter()
    catalog = Catalog(ROOT / config["catalog"])
    model, ids = load_model(config)
    model.model.eval()
    rows = read_json(ROOT / config["training"])
    chosen = {key: 0 for key in config["quotas"]}
    observed = []
    families = set()
    for row in rows:
        origin = row["origin"]
        if not row["target"] or row["family"] in families or chosen[origin] >= config["quotas"][origin]:
            continue
        result = mine(model, ids, catalog, row, config["seed"])
        observed.append(result)
        families.add(row["family"])
        chosen[origin] += 1
    output = ROOT / config["directory"]
    write_json(output / "negatives.json", observed)
    statuses = Counter((row["origin"], "same-family" if row["same_family"] else "other-family")
                       for row in observed if row["correct_minus_competitor"] < 0.5)
    elapsed = perf_counter() - started
    write_json(output / "results.json", {"paired_cases": len(observed), "seconds": elapsed,
        "paired_cases_per_minute": len(observed) * 60 / elapsed, "origins": chosen,
        "near_or_wrong": {f"{a}:{b}": count for (a, b), count in sorted(statuses.items())},
        "negatives_sha256": digest(output / "negatives.json")})


if __name__ == "__main__":
    main()
