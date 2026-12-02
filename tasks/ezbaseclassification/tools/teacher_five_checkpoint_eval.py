"""Compare checkpoints with the fixed two-order 200-path decision policy."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

from framework.methodology.state import ROOT, digest, read_json, write_json
from teacher_five_scope import decision
from teacher_wide_calibration import assess
from teacher_wide_numeric import Catalog, evaluate
from teacher_wide_order_stability import pair, rotate


def cached_reference(entry, config, panels):
    prior = read_json(ROOT / entry["config"])
    exact_keys = ("catalog", "models", "reference", "cohorts", "rotation_seed", "batch_size", "width")
    if any(prior[key] != config[key] for key in exact_keys):
        raise ValueError("Cached baseline settings differ")
    common_inputs = [config["catalog"], *config["cohorts"].values()]
    common_inputs.extend(name for name in config["inputs"] if name.endswith(
        ("/teacher_wide_numeric.py", "/teacher_wide_order_stability.py")))
    for name in common_inputs:
        canonical = (ROOT / name).relative_to(ROOT).as_posix()
        before = prior["inputs"].get(canonical, prior["inputs"].get(name))
        current = config["inputs"].get(canonical, config["inputs"].get(name))
        if before is None or before != current:
            raise ValueError(f"Cached baseline data or software differs: {name}")
    scored = read_json(ROOT / entry["scores"])
    if scored["adapters"]["reference"] != config["reference"]:
        raise ValueError("Cached baseline adapter differs")
    for name, source in panels.items():
        fields = ("id", "expected", "paths")
        for row, prior_row in zip(read_json(ROOT / source), scored["panels"][name]["cases"], strict=True):
            if any(row[key] != prior_row[key] for key in fields):
                raise ValueError("Cached baseline case or candidate order differs")
    return scored["panels"]


def compare(rows, baseline, challenger):
    groups = defaultdict(Counter)
    changes = []
    for source, original, adapted in zip(rows, baseline, challenger, strict=True):
        expected = source["expected"]
        before, after = decision(original), decision(adapted)
        if expected:
            family = expected.rsplit("/", 1)[0]
            groups[family].update(eligible=1, baseline=before == expected, challenger=after == expected)
        if before != after:
            changes.append({"id": source["id"], "expected": expected, "baseline": before, "challenger": after,
                            "language": source["language"], "format": source.get("format", source.get("source_shape"))})
    paired = Counter(gains=0, losses=0)
    for change in changes:
        expected = change["expected"]
        if expected:
            paired.update(gains=change["challenger"] == expected, losses=change["baseline"] == expected)
    return {
        "baseline": assess(baseline, "combined", (0., 0.5, 1.5)),
        "challenger": assess(challenger, "combined", (0., 0.5, 1.5)),
        "group_weighted_exact": {key: sum(counts[key] / counts["eligible"] for counts in groups.values()) / len(groups)
                                 for key in ("baseline", "challenger")},
        "families": len(groups), "paired_changes": paired, "examples": changes,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    config = read_json(parser.parse_args().config)
    for name, checksum in config["inputs"].items():
        if digest(ROOT / name) != checksum:
            raise ValueError(f"Input changed: {name}")
    started = perf_counter()
    directory = ROOT / config["directory"]
    panels, cohorts = {}, {}
    for name, filename in config["cohorts"].items():
        rows = read_json(ROOT / filename)
        if len({row["id"] for row in rows}) != len(rows):
            raise ValueError(f"Repeated evaluation ID in {name}")
        cohorts[name] = rows
        panels[name] = filename
        rotated = directory / f"{name}-alternate.json"
        write_json(rotated, rotate(rows, config["rotation_seed"]))
        panels[f"{name}-alternate"] = rotated.relative_to(ROOT).as_posix()
    scores_path = directory / "scores.json"
    catalog = Catalog(ROOT / config["catalog"])
    evaluation = {**config, "panels": panels, "output": scores_path.relative_to(ROOT).as_posix()}
    previous = None
    if cache := config.get("cached_reference"):
        previous = cached_reference(cache, config, panels)
        first, *others = config["challengers"]
        evaluation.update(reference=first, challengers=others)
    evaluate(evaluation, catalog)
    scores = read_json(scores_path)
    results = {}
    adapters = scores["adapters"]
    if previous:
        first_arm = f"step_{adapters['reference']['steps']}"
        adapters = {**adapters, first_arm: adapters["reference"], "reference": config["reference"]}
    for name, source in cohorts.items():
        names = name, f"{name}-alternate"
        original, alternate = (scores["panels"][label]["cases"] for label in names)
        aligned = {arm: pair(original, alternate, arm, 0.5) for arm in scores["adapters"]}
        if previous:
            aligned[first_arm] = aligned.pop("reference")
            aligned["reference"] = pair(*(previous[label]["cases"] for label in names), "reference", 0.5)
        results[name] = {arm: compare(source, aligned["reference"], values)
                         for arm, values in aligned.items() if arm != "reference"}
    seconds = perf_counter() - started
    count = sum(len(rows) for rows in cohorts.values())
    write_json(directory / "results.json", {
        "paired_cases": count, "paired_cases_per_minute": 60 * count / seconds, "seconds": seconds,
        "adapters": adapters, "scores_sha256": digest(scores_path), "panels": results,
        "cached_baseline_pairs": count if previous else 0,
        "peak_gpu_bytes": scores["peak_gpu_bytes"],
    })


if __name__ == "__main__":
    main()
